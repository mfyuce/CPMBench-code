"""Y4: v3 (eski T3 kirpma) ile v3_t3fix (duzeltilmis) arasinda ayni secimlerin test F1'i; toplam ve saldiri tipine gore
(senaryo tipi kirilimi: o tipin senaryolarindaki tum birimler). Kullanim: python e9_t3fix_table.py ESKI_E9 YENI OUT"""
import sys
from pathlib import Path
import pandas as pd
from sklearn.metrics import f1_score

old, new, out = map(Path, sys.argv[1:4])
man = pd.read_csv(Path.home() / "cpmbench_r1/e1_v3/v3/manifest.csv")[["scenario_id", "attack_type"]]
FAM = ["LP-GNN", "LightGBM", "XGBoost", "LightGBM+komsu", "XGBoost+komsu"]
rows = []
for tag, root in (("v3", old), ("v3_t3fix", new)):
    for s in range(42, 47):
        for f in FAM:
            d = pd.read_csv(root / "sel" / f"s{s}" / f"pred_units_{f}_ayarli.csv.gz").merge(man, on="scenario_id")
            rows.append({"veri": tag, "tohum": s, "aile": f, "kirilim": "toplam", "F1": f1_score(d.y_true, d.y_pred)})
            for at, g in d.groupby("attack_type"):
                if at != "benign_only":
                    rows.append({"veri": tag, "tohum": s, "aile": f, "kirilim": at, "F1": f1_score(g.y_true, g.y_pred)})
r = pd.DataFrame(rows)
r.to_csv(out / "t3fix_tohum.csv", index=False)
t = r.groupby(["kirilim", "aile", "veri"])["F1"].mean().unstack("veri").round(3)
t.to_csv(out / "t3fix_ozet.csv")
with pd.option_context("display.width", 200, "display.max_rows", 100):
    print(t)
