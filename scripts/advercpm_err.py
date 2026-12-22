"""
Egitilmis LiDAR dedektorunun hatasi (AdverCPM'in yayimladigi kare basina tespitler) <-> K2 algi hatasi duzeyleri.
Yontem ve tanimlar veri gorulmeden yazildi: docs/S1b_advercpm_hata.md. K2 degerleri (FAULT_LEVELS) burada DEGISTIRILMEZ.
Veri CARLA benzetimidir; gercek yol olcumu degildir. Arsivler acilmadan okunur; CARLA, GPU, egitim yok.

  python scripts/advercpm_err.py --frames dis_veri/advercpm/frames/pointpillars --out results_r1/advercpm_err/pointpillars --workers 6
"""
import argparse
import io
import json
import math
import sys
import tarfile
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from realism_layers import FAULT_LEVELS   # noqa: E402

REGION = (68.0, 38.0)        # |ileri|, |yan| m: dedektor alani +-70.4 x +-40 m (OpenCOOD point_pillar_late_fusion), 2 m pay
DIST = [0, 10, 20, 30, 40, 50, 60, 80]
MIN_TRACK = 10               # sapma icin en az eslesme sayisi
FP_LINK_M = 3.0              # ardisik iki karede ayni yanlis tespit sayilma uzakligi (dunya cercevesi)
TICK = 2                     # kare adimi (50 ms tik), 10 Hz
Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def k2_expected(level):
    """K2 uretecinin parametrelerinden beklenen degerler (realism_layers.apply_faults; kimlik degisimi haric)."""
    p = FAULT_LEVELS[level]
    L = p["miss_len"]
    return {"miss_rate": L / (1 / p["p_start"] - 1 + L), "miss_start": p["p_start"], "miss_len": L,
            "fp_per_msg": p["fp_rate"] * p["fp_len"], "fp_new": p["fp_rate"], "fp_len": p["fp_len"], "bias_sd": p["bias_sd"]}


def _xy(objs):
    ids = list(objs)
    return ids, np.array([[objs[i]["location"][k] + objs[i]["center"][k] for k in (0, 1)] for i in ids], float).reshape(-1, 2)


def _ego(p, pose):
    yaw = math.radians(pose[4])                      # lidar_pose = [x, y, z, roll, yaw, pitch]
    d = np.asarray(p, float).reshape(-1, 2) - np.asarray(pose[:2], float)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c], 1)


def _inside(e):
    return (np.abs(e[:, 0]) <= REGION[0]) & (np.abs(e[:, 1]) <= REGION[1])


def match(gt, det, gate):
    """Bire bir eslesme, en cok `gate` m -> [(gt, det)]."""
    if not len(gt) or not len(det):
        return []
    d = np.linalg.norm(gt[:, None] - det[None], axis=2)
    r, c = linear_sum_assignment(np.where(d <= gate, d, 1e6))
    return [(i, j) for i, j in zip(r, c) if d[i, j] <= gate]


def vehicle_stats(frames, gate, min_score):
    """Tek aracin sirali kareleri [(tik, kayit, puanlar)] -> toplanabilir sayaclar ve iz listeleri."""
    S, hist, res, fps = defaultdict(float), defaultdict(list), defaultdict(list), []
    for tick, d, score in frames:
        S["frames"] += 1
        pose = d["lidar_pose"]
        gi, g = _xy(d.get("vehicles") or {})
        di, p = _xy(d.get("detected_objects") or {})
        if len(di) != len(score):
            raise ValueError(f"tik {tick}: {len(score)} puan, {len(di)} tespit")
        p = p[score >= min_score]
        ge, pe = _ego(g, pose), _ego(p, pose)
        keep = np.linalg.norm(ge, axis=1) > 1.5      # gonderenin kendisi listedeyse at
        gi, g, ge = [x for x, k in zip(gi, keep) if k], g[keep], ge[keep]
        pairs = match(g, p, gate)
        hit = dict(pairs)
        for i, gid in enumerate(gi):
            if not _inside(ge[i:i + 1])[0]:
                continue
            r = float(np.hypot(*ge[i]))
            b = int(np.searchsorted(DIST, r, side="right") - 1)
            S[f"gt_{b}"] += 1
            S[f"hit_{b}"] += i in hit
            hist[gid].append((tick, i in hit))
            if i in hit:
                res[gid].append((r, *(pe[hit[i]] - ge[i])))
        used, cur = {j for _, j in pairs}, []
        for j in np.flatnonzero(_inside(pe)):
            S["det"] += 1
            if j in used:
                continue
            if len(g) and np.linalg.norm(g - p[j], axis=1).min() <= gate:
                S["dup"] += 1                        # gercek araca yakin ikinci kutu: yanlis pozitif sayilmaz
            else:
                S["fp"] += 1
                cur.append(p[j])
        fps.append((tick, cur))
    # kacirma: iz ilk ve son tespit arasinda (K2 yalniz zaten gorulen nesneyi dusurur); bosluklu kare dizisi izi boler
    for h in hist.values():
        runs = [[h[0]]]
        for a, b in zip(h, h[1:]):
            if b[0] - a[0] != TICK:
                runs.append([])
            runs[-1].append(b)
        for run in runs:
            ok = [x[1] for x in run]
            if True not in ok:
                S["never_seen"] += len(ok)
                continue
            ok = ok[ok.index(True): len(ok) - ok[::-1].index(True)]
            S["span"] += len(ok)
            S["span_miss"] += ok.count(False)
            n = 0
            for v in ok:
                if not v:
                    n += 1
                elif n:
                    S["burst"] += 1
                    S["burst_short"] += n <= 10
                    S["short_miss"] += n if n <= 10 else 0
                    n = 0
    prev, pt = [], None
    for tick, cur in fps:
        old = prev if pt is not None and tick - pt == TICK else []
        linked = match(np.array(old).reshape(-1, 2), np.array(cur).reshape(-1, 2), FP_LINK_M)
        S["fp_new"] += len(cur) - len(linked)
        prev, pt = cur, tick
    tracks = []
    for v in res.values():
        a = np.array(v)
        if len(a) >= MIN_TRACK:
            m = a[:, 1:].mean(0)
            tracks.append((float(m[0]), float(m[1]), len(a)))
            for r, x, y in a:
                b = int(np.searchsorted(DIST, r, side="right") - 1)
                S[f"w2_{b}"] += (x - m[0]) ** 2 + (y - m[1]) ** 2
                S[f"wn_{b}"] += 2
    return dict(S), tracks


def read_episode(path):
    """Arsiv -> {arac: [(tik, kayit, puanlar)]}; yol kenari birimleri (negatif ad) ayri sayilir, kullanilmaz."""
    recs, scores, rsu = defaultdict(dict), {}, set()
    with tarfile.open(path) as t:
        for m in t:
            if not m.isfile():
                continue
            parts = m.name.split("/")
            name, veh = parts[-1], parts[-2] if len(parts) > 1 else ""
            if not name.endswith(("_preds.yaml", "_score.npy")):
                continue
            if not veh.isdigit():
                rsu.add(veh)
                continue
            tick, data = int(name.split("_")[0]), t.extractfile(m).read()
            if name.endswith(".yaml"):
                recs[veh][tick] = yaml.load(data, Loader=Loader)
            else:
                scores[veh, tick] = np.load(io.BytesIO(data), allow_pickle=False).reshape(-1)
    return {v: [(k, d[k], scores.get((v, k), np.zeros(0))) for k in sorted(d)] for v, d in recs.items()}, sorted(rsu)


def _job(a):
    path, gates, min_score = a
    veh, rsu = read_episode(path)
    out = {}
    for gate in gates:
        S, tr = defaultdict(float), []
        for f in veh.values():
            s, t = vehicle_stats(f, gate, min_score)
            for k, v in s.items():
                S[k] += v
            tr += t
        out[gate] = (dict(S), tr)
    return {"episode": path.name.split(".")[0], "vehicles": len(veh), "rsu": rsu, "by_gate": out}


def summarize(parts):
    """[(sayaclar, izler)] -> olculen buyuklukler (bolumler uzerinde havuzlanmis)."""
    S, tr = defaultdict(float), []
    for s, t in parts:
        for k, v in s.items():
            S[k] += v
        tr += t
    q = lambda a, b: float(a / b) if b else float("nan")                            # noqa: E731
    t = np.array(tr, float).reshape(-1, 3)
    mad = lambda x: float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else float("nan")   # noqa: E731
    hits = S["span"] - S["span_miss"]
    r = {"miss_rate": q(S["span_miss"], S["span"]), "miss_start": q(S["burst"], S["burst"] + hits),
         "miss_len": q(S["span_miss"], S["burst"]),
         "miss_rate_short": q(S["short_miss"], S["short_miss"] + hits), "miss_len_short": q(S["short_miss"], S["burst_short"]),
         "never_seen_share": q(S["never_seen"], sum(v for k, v in S.items() if k.startswith("gt_"))),
         "fp_per_msg": q(S["fp"], S["frames"]), "fp_new": q(S["fp_new"], S["frames"]), "fp_len": q(S["fp"], S["fp_new"]),
         "dup_per_msg": q(S["dup"], S["frames"]), "det_per_msg": q(S["det"], S["frames"]),
         "bias_sd": float(np.sqrt((t[:, 0].var() + t[:, 1].var()) / 2)) if len(t) else float("nan"),
         "bias_sd_lon": float(t[:, 0].std()) if len(t) else float("nan"), "bias_sd_lat": float(t[:, 1].std()) if len(t) else float("nan"),
         "bias_mad_lon": mad(t[:, 0]), "bias_mad_lat": mad(t[:, 1]),
         "bias_mean_lon": float(t[:, 0].mean()) if len(t) else float("nan"), "bias_mean_lat": float(t[:, 1].mean()) if len(t) else float("nan"),
         "frames": S["frames"], "tracks": len(t)}
    for b in range(len(DIST) - 1):
        k = f"{DIST[b]}-{DIST[b + 1]}"
        r[f"recall_{k}"] = q(S[f"hit_{b}"], S[f"gt_{b}"])
        r[f"jitter_sd_{k}"] = math.sqrt(q(S[f"w2_{b}"], S[f"wn_{b}"])) if S[f"wn_{b}"] else float("nan")
    return r


def bootstrap(parts, n=1000, seed=2026):
    rng = np.random.default_rng(seed)
    runs = [summarize([parts[i] for i in rng.integers(0, len(parts), len(parts))]) for _ in range(n)]
    return {k: [float(np.nanpercentile([r[k] for r in runs], q)) if not all(math.isnan(r[k]) for r in runs) else float("nan")
                for q in (2.5, 97.5)] for k in runs[0]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gates", type=float, nargs="+", default=[4.0, 2.0], help="ilk deger ana sonuc")
    p.add_argument("--min-score", type=float, default=0.0, help="0 = yayimlanan tespitlerin hepsi")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    files = sorted(a.frames.glob("Town*/*.tar.gz"))
    if not files:
        sys.exit(f"arsiv yok: {a.frames}")
    with Pool(a.workers) as pool:
        eps = pool.map(_job, [(f, a.gates, a.min_score) for f in files], chunksize=1)
    out = {"episodes": len(eps), "vehicles": sum(e["vehicles"] for e in eps), "rsu_skipped": sum(len(e["rsu"]) for e in eps),
           "region_m": REGION, "min_score": a.min_score, "k2": {str(k): k2_expected(k) for k in FAULT_LEVELS}, "gates": {}}
    for g in a.gates:
        parts = [e["by_gate"][g] for e in eps]
        out["gates"][str(g)] = {"value": summarize(parts), "ci95_episode": bootstrap(parts)}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "ozet.json").write_text(json.dumps(out, indent=1))
    m, ci = out["gates"][str(a.gates[0])]["value"], out["gates"][str(a.gates[0])]["ci95_episode"]
    print(f"{len(eps)} bolum, {out['vehicles']} arac, kapi {a.gates[0]} m\n{'olcu':12s} {'dedektor [GA]':28s} K2-1    K2-2")
    for k in k2_expected(1):
        print(f"{k:12s} {m[k]:.3f} [{ci[k][0]:.3f}, {ci[k][1]:.3f}]".ljust(42) + f"{k2_expected(1)[k]:.3f}   {k2_expected(2)[k]:.3f}")


if __name__ == "__main__":
    main()
