"""
A yolu (S5 sonrasi, S2-5 secenegi): uretimde butun gonderen araclara 1 Hz semantik lidar takilirsa gorunurluk referanstan alinir.

Kural (sonuctan once yazildi, 20 Ara): gorunur mu sorusunu referans lidar belirler (en az 1 vurus); gorunen PAY (n = 0..9) sabit dunya
taramasindan gelir (S5, `scan_visibility.counts`, uretim izgarasi). Referans goruyor ama tarama 0 diyorsa n = 1 (ince engel
boslugundan gorulen hedef; kapi 3'teki only_ref ciftleri). Tarama goruyor ama referans gormuyorsa n = 0. Referansin karar veremedigi
yerde tarama aynen kalir: sensor menzili 150 m'yi asan kisim (on kamera/radar 300 m), yarim tarama (kapsama < 0.5) olan sensor, RSU.
Referans 1 Hz: her referans karesinin degeri bir sonrakine kadar tutulur; ilk referanstan onceki tikler taramanin tik 0 degeriyle.

    python scripts/ref_visibility.py --root R --workers 8 [--shard K/N]     # R/scene, R/ref, R/scan -> R/vis/<sid>.npz (ayni bicim)
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ckpt import atomic_write                                                     # noqa: E402
from sensor_geom import RSU_HEIGHT_M, RSU_SENSOR, SENSORS, mounts, rotation       # noqa: E402
from sensor_scene import Scene, iter_jsonl_xz                                     # noqa: E402

REF_RANGE_M = 150.0                     # referans lidar menzili (sensor_scene_gen.ref_attrs)


def merge(v, j, dist, hits, ids):
    """v (12, N) tarama n'i, gozlemci j; hits {sensor id: {aktor: nokta}} -> referansla birlestirilmis (12, N) uint8."""
    v = v.astype(np.uint8).copy()
    for m, s in enumerate(SENSORS):
        h = hits.get(s.id)
        if h is None:                                                # yarim tarama ya da kayit yok: tarama kalir
            continue
        ref = np.array([h.get(int(a), 0) >= 1 for a in ids], bool)
        inside = dist < min(s.range_m, REF_RANGE_M)
        v[m] = np.where(inside, np.where(ref, np.maximum(v[m], 1), 0), v[m])
        v[m, j] = 0
    return v


def hold_from(sc, t, o, g, n, starts):
    """Satirlar yalniz `starts` (artan tik sirasi indeksleri) tiklerinde; her biri bir sonrakine kadar tutulur. Olen gozlemci/hedef
    duser (visibility.hold_fill ile ayni kural, duzensiz araliklarla)."""
    alive = ~np.isnan(sc.pose[:, :, 0])
    idx = {int(v): i for i, v in enumerate(sc.ticks)}
    src = np.array([idx[int(v)] for v in t], int)
    T, O, G, N = [], [], [], []
    ends = list(starts[1:]) + [len(sc.ticks)]
    for i0, i1 in zip(starts, ends):
        rows = np.flatnonzero(src == i0)
        for i in range(i0, i1):
            ok = alive[i, g[rows]] & ((o[rows] < 0) | alive[i, np.maximum(o[rows], 0)])
            r = rows[ok]
            T.append(np.full(len(r), sc.ticks[i])); O.append(o[r]); G.append(g[r]); N.append(n[r])
    cat = lambda x, d: np.concatenate(x).astype(d) if x else np.empty(0, d)
    return cat(T, np.int16), cat(O, np.int16), cat(G, np.int16), (np.concatenate(N) if N else np.empty((0, len(SENSORS)), np.uint8))


def scene_visibility(sc, ref, world, models):
    """Scene + referans satirlari + tarama -> (t, obs, tgt, n) tum tiklerde, ek bilgi sozlugu."""
    import scan_visibility as sv
    from visibility import ref_by_frame
    by, skipped = ref_by_frame(sc, ref)
    at_frame = {f: i for i, f in enumerate(sc.frames)}
    starts = sorted({at_frame[f] for f, _ in by})
    if not starts:
        raise SystemExit(f"{sc.head['scenario_id']}: kullanilabilir referans karesi yok")
    if starts[0] != 0:
        starts = [0] + starts
    pole = np.array([[0.0, 0.0, RSU_HEIGHT_M]])
    T, O, G, N, miss = [], [], [], [], set()
    info = {"ref_frames": len(starts), "half_scans": skipped, "ref_only": 0, "scan_only": 0}
    for i in starts:
        live, act = sv.scene_actors(sc, i, models)
        miss |= act.missing
        at = {int(a): j for j, a in enumerate(live)}
        f = sc.frames[i]
        for k in sc.senders:
            if k not in at:
                continue
            j = at[k]
            v = sv.to_n(*sv.counts(act.c[j], act.R[j], mounts(sc.ext[k]), SENSORS, j, act, world, models))
            hits = by.get((f, k))
            if hits:
                w = merge(v, j, np.linalg.norm(act.c - act.c[j], axis=1), hits, [sc.ids[a] for a in live])
                info["ref_only"] += int(((w > 0) & (v == 0)).sum()); info["scan_only"] += int(((w == 0) & (v > 0)).sum())
                v = w
            v = v.T
            hit = np.flatnonzero(v.any(1))
            T.append(np.full(len(hit), sc.ticks[i])); O.append(np.full(len(hit), k)); G.append(live[hit]); N.append(v[hit])
        for r, p in enumerate(sc.head["rsu"]):
            v = sv.to_n(*sv.counts(np.array([p["x"], p["y"], p["z"]], float), rotation(0.0, 0.0, p["yaw"]), pole, (RSU_SENSOR,), -1,
                                   act, world, models))[0]
            hit = np.flatnonzero(v)
            n = np.zeros((len(hit), len(SENSORS)), np.uint8)
            n[:, 0] = v[hit]
            T.append(np.full(len(hit), sc.ticks[i])); O.append(np.full(len(hit), -(r + 1))); G.append(live[hit]); N.append(n)
    cat = lambda x, d: np.concatenate(x).astype(d) if x else np.empty(0, d)
    out = hold_from(sc, cat(T, np.int16), cat(O, np.int16), cat(G, np.int16),
                    np.concatenate(N) if N else np.empty((0, len(SENSORS)), np.uint8), starts)
    info["missing_models"] = sorted(miss)
    return out, info


def _build(a):
    f, root = a
    import scan_visibility as sv
    t0 = time.time()
    sc = Scene(f)
    rp = Path(root) / "ref" / f.name.replace(".scene.", ".ref.")
    if not rp.exists():
        return f"{sc.head['scenario_id']}: REFERANS YOK, atlandi"
    (t, o, g, n), info = scene_visibility(sc, iter_jsonl_xz(rp), *sv.load_scan(root, sc.head["town"]))
    out = Path(root) / "vis" / f"{sc.head['scenario_id']}.npz"
    atomic_write(out, lambda w: np.savez_compressed(w, t=t, obs=o, tgt=g, n=n))
    return f"{sc.head['scenario_id']}: {len(t)} cift, {info}, {time.time() - t0:.0f} s"


def main(argv=None):
    from visibility import shard_of
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--shard", default="0/1")
    a = p.parse_args(argv)
    files = sorted((a.root / "scene").glob("*.scene.jsonl.xz"))
    if not files:
        sys.exit("sahne yok")
    (a.root / "vis").mkdir(exist_ok=True)
    k, nsh = shard_of(a.shard)
    todo = [f for i, f in enumerate(files) if i % nsh == k and not (a.root / "vis" / f"{f.name.split('.')[0]}.npz").exists()]
    print(f"{len(files)} sahne, {len(todo)} islenecek", flush=True)
    with Pool(a.workers) as pool:
        for m in pool.imap_unordered(_build, [(f, a.root) for f in todo]):
            print(m, flush=True)


if __name__ == "__main__":
    main()
