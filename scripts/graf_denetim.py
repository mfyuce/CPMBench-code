"""
R1 graf denetimi ((c)): algi ve yakinlik grafinin istatistikleri, oracle'a gore eslestirme/kenar P/R.

Anlik goruntu zamanlarinda (her SNAPSHOT_STRIDE tik; GNN'e giren kenarlar yalniz bu tiklerden kurulur):
  - istasyon/kayit sayisi, istasyon basina algilanan nesne, nesnelerin CP istasyonu olma orani (oracle)
  - algi kenari (deployable, kapi 4 m) ve oracle algi kenari (A'nin nesnesinin groundTruthID'si B): P/R
  - kenar olmayan oracle ciftlerinde maliyet (dp, dv) dagilimi: kapi neden reddediyor
  - menzildeki (80 m) CP ciftlerinin oracle'a gore algi orani
  - nesne eslestirme P/R (matching.oracle_match_quality)
  - derece (giris+cikis), saldirgan/benign, algi ve yakinlik 50/100 m; bos komsuluk orani
  - tutarlilik ozelligi (mean_agree) saldirgan/benign, tutarliligin kac dugumde 'varsayilan' (beklenen akran yok) kaldigi

  python graf_denetim.py --dataset WORK/e1_v3/v3_t3fix --n 120 --out ../results_r1/graf_denetimi
"""

import argparse
import json
import math
import random
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from annotations import read_scenario, scenario_files
from gnn_models import SNAPSHOT_STRIDE
from matching import (TimestepView, _cost, consistency_from_view, edges_from_view, match_pairs,
                      oracle_match_quality)
from world_frame import latlon_to_en

GATE = 4.0


def one(path):
    recs = read_scenario(path)
    by_ts = defaultdict(list)
    for r in recs:
        by_ts[r["timestep"]].append(r)
    lab = defaultdict(list)
    for r in recs:
        lab[r["stationID"]].append(r["label"] != "benign")
    att = {s for s, v in lab.items() if np.mean(v) >= 0.5}
    atype = next((r["label"] for r in recs if r["label"] != "benign"), "benign")
    rows, cost_rows = [], []
    max_ts = max(by_ts)
    for ts in range(0, max_ts + 1, SNAPSHOT_STRIDE):
        rs = by_ts.get(ts, [])
        if not rs:
            continue
        sts = sorted({r["stationID"] for r in rs})
        view = TimestepView(rs)
        dep = set(edges_from_view(view, GATE))
        # oracle algi kenari: A'nin bir nesnesinin groundTruthID'si o tikte mesaj gonderen B
        orc = set()
        n_obj = n_obj_cp = 0
        for r in rs:
            for o in r["perceivedObjects"]:
                n_obj += 1
                g = o.get("groundTruthID")
                if g in sts and g != r["stationID"]:
                    n_obj_cp += 1
                    orc.add((r["stationID"], g))
        # kapinin oracle ciftlerinde gordugu maliyet
        for (A, B) in orc:
            C, DP = _cost(view.objs[A], view.self_pv[B][None, :])
            k = int(np.argmin(C[:, 0]))
            cost_rows.append({"C": float(C[k, 0]), "dp": float(DP[k, 0]),
                              "dv": float(np.hypot(*(view.objs[A][k, 2:] - view.self_pv[B][2:]))),
                              "kenar": (A, B) in dep, "A_att": A in att, "B_att": B in att})
        pairs = match_pairs(view, GATE)
        tp, fp, fn = oracle_match_quality(rs, view, pairs)
        cons = consistency_from_view(view, GATE, pairs)
        pos = {}
        for r in rs:
            rp = r["managementContainer"]["referencePosition"]
            pos[r["stationID"]] = latlon_to_en(rp["latitude"], rp["longitude"])
        prox = {}
        n_rng80 = n_rng80_perc = 0
        for i, a in enumerate(sts):
            for b in sts[i + 1:]:
                d = math.dist(pos[a], pos[b])
                for th in (50.0, 100.0):
                    if d <= th:
                        prox.setdefault(th, set()).update({(a, b), (b, a)})
                if d <= 80.0:
                    n_rng80 += 2
                    n_rng80_perc += ((a, b) in orc) + ((b, a) in orc)
        for st in sts:
            deg = lambda E: sum(1 for e in E if st in e)
            rows.append({"sid": path.stem, "atype": atype, "ts": ts, "st": st, "att": st in att, "n_st": len(sts),
                         "deg_dep": deg(dep), "deg_orc": deg(orc), "deg_p50": deg(prox.get(50.0, ())),
                         "deg_p100": deg(prox.get(100.0, ())), "mean_agree": cons.get(st, (np.nan,))[0],
                         "n_obj": len(view.objs[st])})
        rows.append({"sid": path.stem, "ts": ts, "_ozet": 1, "n_obj": n_obj, "n_obj_cp": n_obj_cp,
                     "E_dep": len(dep), "E_orc": len(orc), "E_dep_tp": len(dep & orc),
                     "rng80": n_rng80, "rng80_perc": n_rng80_perc, "m_tp": tp, "m_fp": fp, "m_fn": fn})
    return rows, cost_rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--n", type=int, default=120)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    files = scenario_files(a.dataset)
    random.Random(0).shuffle(files)
    files = files[: a.n]
    with Pool(a.workers) as pool:
        res = pool.map(one, files, chunksize=1)
    rows = pd.DataFrame([r for rs, _ in res for r in rs])
    cost = pd.DataFrame([c for _, cs in res for c in cs])
    oz = rows[rows.get("_ozet") == 1]
    nd = rows[rows.get("_ozet") != 1].copy()
    nd["att"] = nd["att"].astype(bool)
    S = {}
    S["senaryo"] = len(files)
    S["anlik_goruntu"] = len(oz)
    S["istasyon_per_goruntu"] = float(nd.groupby(["sid", "ts"]).size().mean())
    S["nesne_per_mesaj"] = float(oz.n_obj.sum() / len(nd))
    S["nesnelerin_CP_istasyonu_orani_oracle"] = float(oz.n_obj_cp.sum() / oz.n_obj.sum())
    S["kenar_per_goruntu_dep"] = float(oz.E_dep.mean())
    S["kenar_per_goruntu_oracle"] = float(oz.E_orc.mean())
    S["algi_kenari_P_dep_vs_oracle"] = float(oz.E_dep_tp.sum() / max(oz.E_dep.sum(), 1))
    S["algi_kenari_R_dep_vs_oracle"] = float(oz.E_dep_tp.sum() / max(oz.E_orc.sum(), 1))
    S["menzil80_CP_cifti_algilanma_orani_oracle"] = float(oz.rng80_perc.sum() / max(oz.rng80.sum(), 1))
    S["nesne_eslestirme_P"] = float(oz.m_tp.sum() / max(oz.m_tp.sum() + oz.m_fp.sum(), 1))
    S["nesne_eslestirme_R"] = float(oz.m_tp.sum() / max(oz.m_tp.sum() + oz.m_fn.sum(), 1))
    S["nesne_eslestirme_cift_per_goruntu"] = float((oz.m_tp + oz.m_fp).mean())
    for g in ("dep", "orc", "p50", "p100"):
        c = f"deg_{g}"
        S[f"bos_komsuluk_{g}"] = float((nd[c] == 0).mean())
        S[f"derece_ort_{g}_benign"] = float(nd.loc[~nd.att, c].mean())
        S[f"derece_ort_{g}_saldirgan"] = float(nd.loc[nd.att, c].mean())
    if len(cost):
        S["oracle_cift_kapi_gecis"] = float(cost.kenar.mean())
        S["oracle_cift_dp_medyan"] = float(cost.dp.median())
        S["oracle_cift_dv_medyan"] = float(cost.dv.median())
        S["oracle_cift_C_medyan"] = float(cost.C.median())
    S["mean_agree_benign"] = float(nd.loc[~nd.att, "mean_agree"].mean())
    S["mean_agree_saldirgan"] = float(nd.loc[nd.att, "mean_agree"].mean())
    by = nd.groupby(["atype", "att"])[["deg_dep", "deg_orc", "deg_p50", "deg_p100", "mean_agree", "n_obj"]].mean()
    nd.to_csv(a.out / "dugum.csv.gz", index=False)
    cost.to_csv(a.out / "oracle_cift_maliyet.csv.gz", index=False)
    by.round(3).to_csv(a.out / "saldiri_tipi_derece.csv")
    (a.out / "ozet.json").write_text(json.dumps(S, indent=1, ensure_ascii=False))
    print(json.dumps(S, indent=1, ensure_ascii=False))
    print(by.round(3).to_string())


if __name__ == "__main__":
    main()
