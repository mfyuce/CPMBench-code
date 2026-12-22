"""Karisik siddet (v3_sevmix): ayarli modellerin test F1'i, senaryo siddetine gore (saldirili senaryolar; tohum ortalamasi ve std).

  python scripts/sevmix_tablo.py --root OUT/sevmix --manifest D/v3_sevmix/manifest.csv --out siddet.csv
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--root", type=Path, required=True)
p.add_argument("--manifest", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
man = pd.read_csv(a.manifest)
sev = man[man["attack_type"] != "benign_only"].set_index("scenario_id")["severity"]
rows = []
for f in sorted(a.root.glob("sel/s*/pred_units_*_ayarli.csv.gz")):
    d = pd.read_csv(f)
    m = f.name[len("pred_units_"):-len("_ayarli.csv.gz")]
    rows.append((m, f.parent.name, "hepsi", f1_score(d["y_true"], d["y_pred"], zero_division=0)))
    for s, g in d.groupby(d["scenario_id"].map(sev)):            # saldirisiz senaryolar (NaN) disarida
        rows.append((m, f.parent.name, s, f1_score(g["y_true"], g["y_pred"], zero_division=0)))
t = pd.DataFrame(rows, columns=["model", "tohum", "siddet", "F1"])
t = t.groupby(["model", "siddet"], sort=False)["F1"].agg(["count", "mean", "std"]).round(4)
t.to_csv(a.out)
print(t)
