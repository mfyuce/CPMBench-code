"""Ayarli modellerin F1'i, replay (T4) senaryolari sinama kumesinden cikarilinca. Yeniden egitim yok; yalniz sel/ tahminleri.
  python scripts/t4suz_f1.py --sonuc N/sonuc/v3 --manifest N/veri/v3_r1/manifest.csv"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--sonuc", type=Path, required=True)
p.add_argument("--manifest", type=Path, required=True)
a = p.parse_args()
t4 = set(pd.read_csv(a.manifest).query("attack_type == 'replay'")["scenario_id"])
rows = []
for f in sorted(a.sonuc.glob("sel/s*/pred_units_*_ayarli.csv.gz")):
    d = pd.read_csv(f)
    x = d[~d["scenario_id"].isin(t4)]
    rows.append((f.parent.name, f.name[11:-14], f1_score(d["y_true"], d["y_pred"]), f1_score(x["y_true"], x["y_pred"])))
r = pd.DataFrame(rows, columns=["tohum", "model", "F1", "F1_T4suz"])
print(r.groupby("model")[["F1", "F1_T4suz"]].agg(["mean", "std"]).round(4).to_string())
