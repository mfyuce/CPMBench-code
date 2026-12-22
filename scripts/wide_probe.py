"""
Genis iz denetimi: alti saldirinin her biri icin 1 s'lik pencerelerde olcu gruplari; her grup TEK BASINA saldiriyi ne kadar ele veriyor?
Iki duzey: nesne izi (gonderen, objectID) -> isMalicious (T1, T3, T6); istasyon -> mesaj etiketi (hepsi). Grup basina ogrenen yoklama
(senaryo bazinda 70/30, 3 bolme) ve en ayirici tek olcu. Yuksek deger ya saldirinin taniminden gelmeli (--explained) ya duzeltilmeli.
Dedektor ozellikleri degil, HAM yayimlanan alanlar kullanilir (groundTruthID yok).

  python scripts/wide_probe.py --data D/v3_t4fix --workers 32 --out wide_v3.csv [--max-auc 0.75 --explained docs/wide_explained.csv]
"""
import argparse
import csv
import math
import random
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                             # noqa: E402
import pandas as pd                                            # noqa: E402
from annotations import ann_path, iter_public, scenario_files  # noqa: E402
from world_frame import ego_to_world_xy, ego_yaw               # noqa: E402

WIN = 10
OBJ = {"konum_gurultu": ["o_ego", "o_world", "o_drift", "o_d2"], "hiz_degisimi": ["o_vrange", "o_vconst", "o_turn", "o_acc"],
       "hiz": ["o_speed"], "guven": ["o_conf", "o_conf_sd"], "kimlik": ["o_id"], "z": ["o_z", "o_z0", "o_zsd"], "sinif": ["o_veh"],
       "sira": ["o_idx", "o_last"], "ilk_gorunme": ["o_first_d", "o_first_t", "o_age", "o_miss"], "uzaklik": ["o_dist"]}
STA = {"zaman": ["s_n", "s_dt_max", "s_first_t"], "kendi_hareketi": ["s_jump", "s_jump_sd", "s_head", "s_acc"], "arac_alanlari": ["s_len", "s_wid", "s_hei"],
       "kendi_hizi": ["s_speed", "s_accel"], "istasyon_no": ["s_id"], "irtifa": ["s_alt"], "nesne_sayisi": ["s_nobj", "s_nobj_sd"],
       "nesne_yenilenme": ["s_new", "s_gone"], "istasyonlar_arasi_kopya": ["s_dup_id", "s_dup_v", "s_dup_dim", "s_dup_kin"],
       "kendi_gecmisi_kopya": ["s_self_dup"]}


def scenario(f):
    tracks, stas, obj_rows, sta_rows = defaultdict(list), defaultdict(list), [], []
    kind, by_ts = "benign_only", defaultdict(list)
    for r, a in zip(iter_public(f), iter_public(ann_path(f))):
        by_ts[r["timestep"]].append((r, a))
        if a["label"] != "benign":
            kind = a["label"]
    seen = defaultdict(set)
    for ts in sorted(by_ts):
        recs = by_ts[ts]
        ids, vel, dim, kin = Counter(), Counter(), Counter(), Counter()
        for r, _ in recs:
            vd = r["stationDataContainer"]["vehicleData"]
            ids.update({o["objectID"] for o in r["perceivedObjects"]})
            vel.update({(o["xSpeed"], o["ySpeed"]) for o in r["perceivedObjects"] if abs(o["xSpeed"]) + abs(o["ySpeed"]) > 1})
            dim[vd["length"], vd["width"], vd["height"]] += 1
            kin[vd["speed"], vd["heading"], vd["acceleration"]] += vd["speed"] > 0.5
        for r, a in recs:
            st, vd, rp = r["stationID"], r["stationDataContainer"]["vehicleData"], r["managementContainer"]["referencePosition"]
            y = ego_yaw(vd["heading"])
            c, s = math.cos(y), math.sin(y)
            mal = {o["objectID"] for o in a["objects"] if o["isMalicious"]}
            os_, n = r["perceivedObjects"], len(r["perceivedObjects"])
            mv = [(o["xSpeed"], o["ySpeed"]) for o in os_ if abs(o["xSpeed"]) + abs(o["ySpeed"]) > 1]
            cont = {(o["objectID"], o["xDistance"], o["yDistance"]) for o in os_}
            E, N = ego_to_world_xy(rp["latitude"], rp["longitude"], vd["heading"], 0.0, 0.0)
            stas[st].append((ts, E, N, vd["speed"], y, vd["acceleration"], vd["length"], vd["width"], vd["height"], rp["altitude"], n,
                             np.mean([ids[o["objectID"]] > 1 for o in os_]) if n else 0.0, np.mean([vel[v] > 1 for v in mv]) if mv else 0.0,
                             dim[vd["length"], vd["width"], vd["height"]] > 1, kin[vd["speed"], vd["heading"], vd["acceleration"]] > 1,
                             len(cont & seen[st]) / n if n else 0.0, r["generationDeltaTime"], a["label"] != "benign", frozenset(o["objectID"] for o in os_)))
            seen[st] |= cont
            for i, o in enumerate(os_):
                P = ego_to_world_xy(rp["latitude"], rp["longitude"], vd["heading"], o["xDistance"], o["yDistance"])
                tracks[st, o["objectID"]].append((ts, o["xDistance"], o["yDistance"], o["xSpeed"], o["ySpeed"], *P, o["xSpeed"] * c - o["ySpeed"] * s,
                                                  o["xSpeed"] * s + o["ySpeed"] * c, o["detectionConfidence"], o["zDistance"],
                                                  o["objectClassification"] == "vehicle", i, i == n - 1, o["objectID"] in mal))
    t0 = min(by_ts)
    for (st, oid), v in tracks.items():
        v = np.array(v, float)
        d0, f0 = math.hypot(v[0, 1], v[0, 2]), v[0, 0] - t0
        for w in np.split(v, np.flatnonzero(np.diff(v[:, 0] // WIN)) + 1):
            if len(w) < 5:
                continue
            g = np.diff(w[:, 0])
            k, dist = g == 1, np.hypot(w[:, 1], w[:, 2])
            if k.sum() < 4:
                continue
            sd, dd, sp = 0.1 + 0.02 * dist.mean(), np.diff(w, axis=0)[k], np.hypot(w[:, 7], w[:, 8])
            a, span = w[:-1][k], (w[-1, 0] - w[0, 0]) / 10
            hd = np.unwrap(np.arctan2(w[:, 8], w[:, 7]))
            obj_rows.append((kind, f.name, w[0, 14], np.hypot(dd[:, 1] - a[:, 3] / 10, dd[:, 2] - a[:, 4] / 10).mean() / sd,
                             np.hypot(dd[:, 5] - a[:, 7] / 10, dd[:, 6] - a[:, 8] / 10).mean() / sd,
                             math.hypot(w[-1, 5] - w[0, 5] - w[:, 7].mean() * span, w[-1, 6] - w[0, 6] - w[:, 8].mean() * span) / sd,
                             np.hypot(np.diff(w[:, 1], 2), np.diff(w[:, 2], 2)).mean() / sd,
                             np.ptp(sp), np.mean(np.hypot(dd[:, 7], dd[:, 8]) < 0.02), np.ptp(hd) if sp.min() > 1 else 0.0, abs(sp[-1] - sp[0]) / max(span, 0.1),
                             sp.mean(), w[:, 9].mean() + 0.005 * dist.mean(), w[:, 9].std(), oid, w[:, 10].mean(), np.mean(w[:, 10] == 0), w[:, 10].std(),
                             w[:, 11].mean(), w[:, 12].mean(), w[:, 13].mean(), d0, f0, w[0, 0] - v[0, 0], 1 - len(w) / WIN, dist.mean()))
    for st, v in stas.items():
        m = np.array([x[:-1] for x in v], float)
        sets = [x[-1] for x in v]
        cut = np.flatnonzero(np.diff(m[:, 0] // WIN)) + 1
        for ix in np.split(np.arange(len(m)), cut):
            w = m[ix]
            if len(w) < 5:
                continue
            g, b = np.diff(w[:, 0]) / 10, w[:-1]
            j = np.hypot(np.diff(w[:, 1]) - b[:, 3] * np.cos(b[:, 4]) * g, np.diff(w[:, 2]) - b[:, 3] * np.sin(b[:, 4]) * g)
            new = np.mean([len(sets[i] - sets[i - 1]) for i in ix[1:]])
            gone = np.mean([len(sets[i - 1] - sets[i]) for i in ix[1:]])
            dt = np.diff(m[max(0, ix[0] - 1): ix[-1] + 1, 16]) % 65536
            sta_rows.append((kind, f.name, w[:, 17].max(), len(w), dt.max(), m[0, 0] - t0, j.mean(), j.std(), np.ptp(np.unwrap(w[:, 4])),
                             np.abs(np.diff(w[:, 3]) / g - np.abs(b[:, 5])).mean(), w[0, 6], w[0, 7], w[0, 8], w[:, 3].mean(), w[:, 5].mean(), st, w[:, 9].mean(),
                             w[:, 10].mean(), w[:, 10].std(), new, gone, *w[:, 11:16].mean(0)))
    return obj_rows, sta_rows


def probe(d, groups, splits=3, cap=150_000):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    sc, out = sorted(d["sc"].unique()), []
    if d["y"].nunique() < 2:
        return out
    for g, cols in groups.items():
        auc = []
        for s in range(splits):
            o = sc[:]
            random.Random(s).shuffle(o)
            cut = set(o[: int(0.7 * len(o))])
            tr, te = d[d["sc"].isin(cut)], d[~d["sc"].isin(cut)]
            if tr["y"].nunique() < 2 or te["y"].nunique() < 2:
                continue
            tr = tr.sample(min(len(tr), cap), random_state=s)
            m = HistGradientBoostingClassifier(max_iter=100, random_state=s).fit(tr[cols].values, tr["y"])
            auc.append(roc_auc_score(te["y"], m.predict_proba(te[cols].values)[:, 1]))
        one = {c: roc_auc_score(d["y"], d[c]) for c in cols}
        b = max(one, key=lambda c: abs(one[c] - 0.5))
        out.append((g, float(np.mean(auc)) if auc else np.nan, b, one[b]))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-auc", type=float, help="kapi: aciklanmamis bir grup bunu asarsa cikis kodu 1")
    p.add_argument("--explained", type=Path, help="CSV: attack,level,group,reason")
    a = p.parse_args(argv)
    O, S = [], []
    with Pool(a.workers) as pool:
        for o, s in pool.imap_unordered(scenario, scenario_files(a.data)):
            O += o
            S += s
    ok = set()
    if a.explained:
        with open(a.explained) as f:
            ok = {(r["attack"], r["level"], r["group"]) for r in csv.DictReader(f)}
    rows = []
    for lvl, R, G in (("nesne", O, OBJ), ("istasyon", S, STA)):
        d = pd.DataFrame(R, columns=["kind", "sc", "y"] + [c for g in G.values() for c in g])
        d["y"] = d["y"].astype(int)
        for k, x in d.groupby("kind"):
            rows += [(k, lvl, int(x["y"].sum()), *r) for r in probe(x.reset_index(drop=True), G)]
            if lvl == "nesne":                  # duran nesneler (cogunluk) hiz olculerini sisirir: yalniz hareketli nesnelerde ayrica
                x = x[x["o_speed"] > 1].reset_index(drop=True)
                rows += [(k, "hareketli nesne", int(x["y"].sum()), *r) for r in probe(x, {g: OBJ[g] for g in ("konum_gurultu", "hiz_degisimi", "hiz", "z")})]
    d = pd.DataFrame(rows, columns=["attack", "level", "n_pos", "group", "auc", "best_single", "single_auc"])
    d["explained"] = [(r.attack, r.level, r.group) in ok for r in d.itertuples()]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out, index=False)
    print(d.pivot_table(index=["level", "group"], columns="attack", values="auc", sort=False).round(2).to_string())
    if a.max_auc is not None:
        bad = d[~d["explained"] & ((d["auc"] > a.max_auc) | ((d["single_auc"] - 0.5).abs() > a.max_auc - 0.5))]
        if len(bad):
            sys.exit("IZ (aciklanmamis):\n" + bad.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
