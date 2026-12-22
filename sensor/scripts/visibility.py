"""
Cevrimdisi gorunurluk (S2a D yolu): sahne kaydi + sabit kutular -> her (tik, gozlemci, hedef) icin 12 montaj noktasindan gorunen
ornek sayisi (0-9). Gozlemciler CPM gonderebilecek 38 arac ve RSU noktalari.

  python scripts/visibility.py build --root R --workers 4            # vis/<sid>.npz; biten sahne atlanir, kesilirse ayni komut surdurur
  python scripts/visibility.py compare --root R --out uyusma.csv     # on deney: D yolunu referans lidarla karsilastirir

  python scripts/visibility.py compare --root R --out u.csv --rays cast      # ayni olcut, C yolu (ray_visibility.py)
  python scripts/visibility.py pedcheck --root R                     # referans lidar yayayi goruyor mu; gormuyorsa cikis 1

npz: t, obs, tgt (int16; obs < 0 ise RSU -(k+1)), n (uint8, satir x 12). Yalniz en az bir noktadan gorulen ciftler yazilir.
`compare` kabul olcutu (S2a, sonuctan once sabit): her noktada kesinlik VE duyarlilik >= 0.95. `--trees` agac kutularini da engel sayar.
"""
import argparse

import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ckpt import atomic_write                                                     # noqa: E402
from sensor_geom import RSU_HEIGHT_M, RSU_SENSOR, SENSORS, mounts, rotation, visible_counts   # noqa: E402
from sensor_scene import OCCLUDERS, Scene, iter_jsonl_xz, load_static             # noqa: E402

LIMIT = 0.95
BINS = (0, 20, 40, 80, 150)
PED_NEAR_M, PED_MIN_RATE, PED_MIN_PAIRS = 20.0, 0.5, 20     # yaya kontrolu, kosudan once sabit (VARSAYIM; ikinci on deneyde oran 0.01)
MIN_RAY_MATCH = 0.9                                         # isin kareleri referans karelerinin en az bu kadarini kapsamali


def scene_visibility(sc, static, every=1):
    """Scene -> (t, obs, tgt, n) dizileri."""
    T, O, G, N = [], [], [], []
    M = {k: mounts(sc.ext[k]) for k in sc.senders}
    pole = np.array([[0.0, 0.0, RSU_HEIGHT_M]])
    for i in range(0, len(sc.ticks), every):
        live, dyn = sc.boxes(i)
        at = {int(a): j for j, a in enumerate(live)}
        for k in sc.senders:
            if k not in at:
                continue
            j = at[k]
            v = visible_counts(dyn[0][j], dyn[2][j], M[k], SENSORS, j, dyn, static).T
            hit = np.flatnonzero(v.any(1))
            T.append(np.full(len(hit), sc.ticks[i])); O.append(np.full(len(hit), k)); G.append(live[hit]); N.append(v[hit])
        for r, p in enumerate(sc.head["rsu"]):
            v = visible_counts(np.array([p["x"], p["y"], p["z"]]), rotation(0.0, 0.0, p["yaw"]), pole, (RSU_SENSOR,), -1, dyn, static)[0]
            hit = np.flatnonzero(v)
            n = np.zeros((len(hit), len(SENSORS)), np.uint8)
            n[:, 0] = v[hit]
            T.append(np.full(len(hit), sc.ticks[i])); O.append(np.full(len(hit), -(r + 1))); G.append(live[hit]); N.append(n)
    cat = lambda x, d: np.concatenate(x).astype(d) if x else np.empty(0, d)
    return cat(T, np.int16), cat(O, np.int16), cat(G, np.int16), (np.concatenate(N) if N else np.empty((0, len(SENSORS)), np.uint8))


def shard_of(spec):
    """'K/N' -> (K, N); sirali sahne listesinde i % N == K olanlar bu makinenin payi (cok makineli bolme)."""
    k, n = (int(x) for x in spec.split("/"))
    if not 0 <= k < n:
        raise ValueError(f"gecersiz parca: {spec}")
    return k, n


def hold_fill(sc, t, o, g, n, every):
    """Seyrek tiklerde (her `every`.) hesaplanmis gorunurlugu butun tiklere yayar: arada son hesaplanan deger tutulur (S2-3 a).
    Yalniz o tikte hem gozlemcisi (RSU her zaman) hem hedefi canli olan satirlar kalir; araya yeni giren aktor bir sonraki
    hesaplanan tike kadar gorunmez. Cikti visibility.scene_visibility ile ayni bicim ve tik sirasinda."""
    if every <= 1 or not len(t):
        return t, o, g, n
    alive = ~np.isnan(sc.pose[:, :, 0])
    idx = {int(v): i for i, v in enumerate(sc.ticks)}
    src = np.array([idx[int(v)] for v in t])
    T, O, G, N = [], [], [], []
    for i0 in range(0, len(sc.ticks), every):
        rows = np.flatnonzero(src == i0)
        for i in range(i0, min(i0 + every, len(sc.ticks))):
            ok = alive[i, g[rows]] & ((o[rows] < 0) | alive[i, np.maximum(o[rows], 0)])
            r = rows[ok]
            T.append(np.full(len(r), sc.ticks[i])); O.append(o[r]); G.append(g[r]); N.append(n[r])
    return (np.concatenate(T).astype(t.dtype), np.concatenate(O).astype(o.dtype), np.concatenate(G).astype(g.dtype), np.concatenate(N))


def _build(a):
    f, root, labels, scan, every = a
    t0 = time.time()
    sc = Scene(f)
    note = ""
    if scan:                                                         # ucuncu yol (S5): sabit dunya taramasi
        import scan_visibility as sv
        t, o, g, n, miss = sv.scene_visibility(sc, *sv.load_scan(root, sc.head["town"]), every=every)
        note = f", modelsiz {len(miss)} tur" if miss else ""
    else:
        t, o, g, n = scene_visibility(sc, load_static(root, sc.head["town"], labels), every=every)
    t, o, g, n = hold_fill(sc, t, o, g, n, every)
    out = Path(root) / "vis" / f"{sc.head['scenario_id']}.npz"
    atomic_write(out, lambda w: np.savez_compressed(w, t=t, obs=o, tgt=g, n=n))
    return f"{sc.head['scenario_id']}: {len(t)} cift, {time.time() - t0:.0f} s{note}"


def ref_by_frame(sc, ref):
    """Kullanilabilir referans taramalari: (kare, gozlemci sirasi) -> {sensor: {aktor: nokta}}, atilan yarim tarama sayisi."""
    known = set(sc.frames)
    col = {a: k for k, a in enumerate(sc.ids)}
    by, skipped = defaultdict(dict), 0
    for r in ref:
        if r["sensor"] == "cam_front_pix" or r["frame"] not in known:
            continue
        if r["cov"] < 0.5:                                           # yarim tarama (acik alanda bos yonler dogal, esik bu yuzden gevsek)
            skipped += 1
            continue
        by[(r["frame"], col[r["obs"]])][r["sensor"]] = {int(k): v for k, v in r["hits"].items()}
    return by, skipped


def compare_scene(sc, static, ref, min_hits=1, rays=None, scan=None, eps=None):
    """Referans satirlari -> (sensor, tur, uzaklik araligi) basina [ikisi gorur, yalniz bizim yol, yalniz referans, hicbiri].
    rays: ray_visibility.load_rays ciktisi (C yolu); scan: (dunya, modeller), ucuncu yol (S5), referans isin izgarasiyla; yoksa D yolu."""
    from ray_visibility import ref_sensors
    at_frame = {f: i for i, f in enumerate(sc.frames)}
    by, skipped = ref_by_frame(sc, ref)
    if rays is not None:
        match = sum(k in rays for k in by) / max(1, len(by))
        if match < MIN_RAY_MATCH:
            raise SystemExit(f"DUR: isin kareleri referansin yalniz {match:.2f} kadarini kapsiyor")
        by = {k: v for k, v in by.items() if k in rays}
    sens = ref_sensors()
    out = defaultdict(lambda: np.zeros(4, int))
    for (f, k), hits in sorted(by.items()):
        live, dyn = sc.boxes(at_frame[f])
        j = int(np.flatnonzero(live == k)[0])
        if scan is not None:
            import scan_visibility as sv
            _, act = sv.scene_actors(sc, at_frame[f], scan[1])
            v = sv.counts(act.c[j], act.R[j], mounts(sc.ext[k]), sens, j, act, *scan, grid=sv.ref_grid(),
                          eps=sv.EPS_M if eps is None else eps)[0]
        elif rays is None:
            v = visible_counts(dyn[0][j], dyn[2][j], mounts(sc.ext[k]), sens, j, dyn, static)
        else:
            zero = np.zeros(len(sens), int)
            v = np.array([rays[(f, k)].get(int(a), zero) for a in live]).T
        dist = np.linalg.norm(dyn[0] - dyn[0][j], axis=1)
        for m, s in enumerate(sens):
            if s.id not in hits:
                continue
            for q, a in enumerate(live):
                if q == j or dist[q] >= BINS[-1]:
                    continue
                d, r = v[m, q] > 0, hits[s.id].get(sc.ids[a], 0) >= min_hits
                b = int(np.searchsorted(BINS, dist[q], "right")) - 1
                out[(s.name, sc.actors[a]["kind"], f"{BINS[b]}-{BINS[b + 1]}")][0 if d and r else 1 if d else 2 if r else 3] += 1
    return out, skipped


def ped_control(total):
    """Yayayi goren kontrol: D'nin PED_NEAR_M icinde gordugu yayalarin kacina referans isini degiyor. -> (oran, cift, gecti mi)"""
    near = f"0-{PED_NEAR_M:g}"
    c = sum((v for k, v in total.items() if k[-2] == "pedestrian" and k[-1] == near), np.zeros(4, int))
    n = int(c[0] + c[1])
    rate = float(c[0] / n) if n else 0.0
    return rate, n, n >= PED_MIN_PAIRS and rate >= PED_MIN_RATE


def summarize(counts):
    """{(kasaba, sensor, tur, aralik): 4'lu} -> satirlar (her boyutta '*' toplamlariyla) ve kabul karari."""
    agg = defaultdict(lambda: np.zeros(4, int))
    for (town, s, k, b), c in counts.items():
        for key in {(town, s, "*", "*"), ("*", s, "*", "*"), ("*", s, k, "*"), ("*", s, "*", b), ("*", "*", k, b)}:
            agg[key] += c
    rows = []
    for (town, s, k, b), (tp, fp, fn, tn) in sorted(agg.items()):
        rows.append({"town": town, "sensor": s, "kind": k, "dist": b, "both": tp, "only_D": fp, "only_ref": fn, "neither": tn,
                     "precision": round(tp / max(1, tp + fp), 4), "recall": round(tp / max(1, tp + fn), 4),
                     "agreement": round((tp + tn) / max(1, tp + fp + fn + tn), 4)})
    main_ = [r for r in rows if r["town"] == r["kind"] == r["dist"] == "*" and r["sensor"] != "*"]
    ok = len(main_) == len(SENSORS) and all(min(r["precision"], r["recall"]) >= LIMIT for r in main_)
    return rows, ok


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--workers", type=int, default=4)
    b.add_argument("--shard", default="0/1", help="K/N: yalniz sirali sahnelerden i %% N == K olanlar (makinelere bolme)")
    b.add_argument("--every", type=int, default=1, help="gorunurluk her N. tikte hesaplanir, arasi son deger (S2-3 a: 10 = 1 Hz)")
    c = sub.add_parser("compare")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--min-hits", type=int, default=1)
    c.add_argument("--rays", choices=("cast", "project"))
    k = sub.add_parser("pedcheck")
    for q in (b, c, k):
        q.add_argument("--root", type=Path, required=True)
        q.add_argument("--trees", action="store_true")
    for q in (b, c):
        q.add_argument("--scan", action="store_true", help="ucuncu yol: R/scan taramasindan (S5); --trees'i yok sayar")
    c.add_argument("--scan-drop", default="", help="TANI (S5 kapi 3): bu CARLA etiketlerindeki sabit vokseller engel sayilmaz, or. 1,2,10,24,25")
    c.add_argument("--eps", type=float, help="TANI: hedefe bu kadar yakin sabit carpma sayilmaz (varsayilan scan_visibility.EPS_M)")
    c.add_argument("--ground", choices=("voxel", "surface"), help="zemin modu (varsayilan scan_world.GROUND_MODE)")
    c.add_argument("--porous", help="AYAR (yalniz 0-11): ince,bitki voksel durdurma olasiligi, or. 0.5,0.7 (varsayilan scan_world.POROUS)")
    c.add_argument("--scenes", default="", help="yalniz bu sahne kimlikleri, virgulle (or. s00006,s00007)")
    a = p.parse_args(argv)
    labels = OCCLUDERS + (("Vegetation",) if a.trees else ())
    files = sorted((a.root / "scene").glob("*.scene.jsonl.xz"))
    if not files:
        sys.exit("sahne yok")
    if a.cmd == "build":
        (a.root / "vis").mkdir(exist_ok=True)
        k, nsh = shard_of(a.shard)
        todo = [f for i, f in enumerate(files) if i % nsh == k and not (a.root / "vis" / f"{f.name.split('.')[0]}.npz").exists()]
        if a.scan:
            from sensor_scene import read_header
            gone = sorted({read_header(f)["town"] for f in todo} - {q.stem for q in (a.root / "scan").glob("*.npz")})
            if gone:
                sys.exit(f"tarama yok: {', '.join(gone)} (once CARLA taramasi)")
        print(f"{len(files)} sahne, {len(todo)} islenecek", flush=True)
        with Pool(a.workers) as pool:
            for m in pool.imap_unordered(_build, [(f, a.root, labels, a.scan, a.every) for f in todo]):
                print(m, flush=True)
        return
    rays = getattr(a, "rays", None)
    total, ped, n = defaultdict(lambda: np.zeros(4, int)), defaultdict(lambda: np.zeros(4, int)), 0
    for f in files:
        rp = a.root / "ref" / f.name.replace(".scene.", ".ref.")
        if getattr(a, "scenes", "") and f.name.split(".")[0] not in a.scenes.split(","):
            continue
        if not rp.exists():
            continue
        sc = Scene(f)
        st, hits = load_static(a.root, sc.head["town"], labels), getattr(a, "min_hits", 1)
        got, skipped = compare_scene(sc, st, iter_jsonl_xz(rp), hits)
        for k, v in got.items():
            ped[k] += v
        if rays:
            from ray_visibility import load_rays
            got, _ = compare_scene(sc, st, iter_jsonl_xz(rp), hits, load_rays(a.root / "ray" / f"{sc.head['scenario_id']}.npz", rays))
        elif getattr(a, "scan", False):                              # yaya kontrolu D'nin ciftleriyle kalir (referansin denetimi)
            import scan_visibility as sv
            drop = tuple(int(x) for x in a.scan_drop.split(",") if x)
            got, _ = compare_scene(sc, st, iter_jsonl_xz(rp), hits, scan=sv.load_scan(a.root, sc.head["town"], drop=drop, ground=a.ground,
                                                                            porous=tuple(map(float, a.porous.split(","))) if a.porous else None),
                                   eps=a.eps)
        n += 1
        print(f"{sc.head['scenario_id']}: yarim tarama {skipped}", flush=True)
        for k, v in got.items():
            total[(sc.head["town"],) + k] += v
    if not n:
        sys.exit("referans kaydi yok")
    rate, pairs, seen = ped_control(ped)
    print(f"yaya kontrolu: D'nin {PED_NEAR_M:g} m icinde gordugu {pairs} yaya ciftinin {rate:.3f} kadarini referans goruyor")
    if not seen:
        print(f"UYARI: yaya kontrolu GECMEDI (en az {PED_MIN_PAIRS} cift ve oran {PED_MIN_RATE} gerekir)")
    if a.cmd == "pedcheck":
        sys.exit(0 if seen else 1)
    import csv
    if not total:
        sys.exit("DUR: kullanilabilir referans taramasi yok (hepsi yarim); uyusma hesaplanamadi, dosya yazilmadi")
    rows, ok = summarize(total)
    with open(a.out, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["town"] == r["kind"] == r["dist"] == "*":
            print(f"{r['sensor']:20s} kesinlik {r['precision']:.3f} duyarlilik {r['recall']:.3f} ham {r['agreement']:.3f}")
    path = f"C yolu ({rays})" if rays else "D yolu"
    if ok and not seen:
        sys.exit(f"KARAR YOK: {path} esigi geciyor ama referans yayayi gormuyor")
    print(f"KABUL: {path}" if ok else f"RET: {path}, en az bir noktada < {LIMIT}")


if __name__ == "__main__":
    main()
