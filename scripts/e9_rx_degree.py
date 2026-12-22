"""Derece denetimi, alici gorunumu: alici grafindaki komsu derecesi tek basina saldiri birimini benign birimden ne kadar ayirir
(birim duzeyi max(AUC, 1-AUC)). Onbellek: rx_v1 gorunumleri (e9_rx.py prep). scripts/ icinden calistir."""
import glob, pickle, sys
import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, ".")
from nbr_features import _agg_seq
man = pd.read_csv("data/e1_v3/v3/manifest.csv").set_index("scenario_id")["attack_type"]
for ch in ("ideal", "orta", "kotu"):
    for g, tag in (("proximity_p50", "p50"), ("proximity_only_p100", "o100")):
        rows = []
        for f in sorted(glob.glob(f"cache/cpmbench/rx_v1/{ch}_{g}_k3/*.pkl")):
            for s in pickle.load(open(f, "rb")):
                d = _agg_seq(s, tag)
                y = {(s["station_ids"][i], int(sn.ts) // 10): int(sn.y_w[i])
                     for sn in s["snapshots"] for i in sn.mask_w.nonzero().flatten().tolist()}
                d["y"] = [y[(st, w)] for st, w in zip(d["station_id"], d["window"])]
                d["at"] = man[s["scenario_id"]]
                rows.append(d[["y", "at", f"nb_{tag}_deg"]].rename(columns={f"nb_{tag}_deg": "deg"}))
        t = pd.concat(rows)
        ben = t[t.y == 0]
        out = []
        for at in ("sybil", "position_falsification", "ghost_vehicle"):
            atk = t[(t.y == 1) & (t["at"] == at)]
            if len(atk) == 0: continue
            yy = np.r_[np.ones(len(atk)), np.zeros(len(ben))]
            a = roc_auc_score(yy, np.r_[atk.deg, ben.deg]); out.append(f"{at} {max(a,1-a):.3f}")
        print(ch, tag, "|", "; ".join(out), flush=True)
