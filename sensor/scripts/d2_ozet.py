"""D2 egitim ozeti: lp.json F1'leri + tahmin dosyalarindan yeniden hesap. python d2_ozet.py <R dizini>"""
import sys, json, glob
FAM = sys.argv[2] if len(sys.argv) > 2 else "lp"; NAME = {"lp": "LP-GNN", "lgbm": "LightGBM", "lgbm_nbr": "LightGBM+komsu"}[FAM]
from pathlib import Path
import pandas as pd
R = Path(sys.argv[1]); rows = []
for s in range(42, 47):
    d = json.loads((R / f"sel/s{s}/{FAM}.json").read_text())
    for c, v in d["test_sets"].items():
        p = pd.read_csv(R / c / f"sel/s{s}/pred_units_{NAME}_ayarli.csv.gz")
        y = p[[x for x in ("y_true", "label", "y") if x in p][0]].astype(int); h = p[[x for x in ("y_pred", "pred") if x in p][0]].astype(int)
        f = 2 * (y & h).sum() / (y.sum() + h.sum())
        rows.append(dict(seed=s, condition=c, test_F1=v["test_F1"], F1_yeniden=f, n=len(p), n_json=v["n_test_units"], val_F1=d["val_F1"], secs=d["secs"]))
t = pd.DataFrame(rows); t.to_csv(R.parent / ("ozet_D2" + ("" if R.name == "R" else f"_{R.name}") + ("" if FAM == "lp" else f"_{FAM}") + ".csv"), index=False)
print("azami fark", (t.test_F1 - t.F1_yeniden).abs().max(), "n esit", (t.n == t.n_json).all(), len(t))
w = t.pivot(index="seed", columns="condition", values="test_F1")[["day", "night", "rain", "fog"]]; print(w.round(4)); print(w.agg(["mean", "std"]).round(4))
