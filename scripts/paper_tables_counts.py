# R1 hakem istegi (R1-6, R2-3, R2-9): senaryo sayilari (saldiri x kasaba, saldiri x hava, bolme) ve test birimi pozitif/negatif sayilari.
# python paper_tables_counts.py --out ../results_r1/paper_tables
import argparse
from pathlib import Path
import pandas as pd

R = Path.home() / "cpmbench_r1"
ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--manifest", type=Path, default=R / "e1_v3/v3/manifest.csv")
ap.add_argument("--scenarios", type=Path, default=R / "e1_v3/scenarios.csv")
ap.add_argument("--preds", default=str(R / "results_r1/graf_kontrol/main_lp_perc/s{s}.test.csv.gz"), help="{s} = tohum")
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
man = pd.read_csv(a.manifest)
sc = pd.read_csv(a.scenarios)[["scenario_id", "town", "weather"]]
d = man.merge(sc, on="scenario_id", how="left")
pd.crosstab(d.attack_type, d.town, margins=True).to_csv(a.out / "senaryo_saldiri_kasaba.csv")
pd.crosstab(d.attack_type, d.weather, margins=True).to_csv(a.out / "senaryo_saldiri_hava.csv")
pd.crosstab(d.attack_type, d.attacker_ratio, margins=True).to_csv(a.out / "senaryo_saldiri_oran.csv")
rows, per = [], []
for s in (42, 43, 44, 45, 46):
    t = pd.read_csv(a.preds.format(s=s))[["scenario_id", "y_true"]]
    t = t.merge(d[["scenario_id", "attack_type"]], on="scenario_id")
    rows.append(dict(seed=s, test_scenarios=t.scenario_id.nunique(), units=len(t), positive=int(t.y_true.sum()),
                     negative=int((1 - t.y_true).sum()), pos_rate=round(t.y_true.mean(), 4)))
    g = t.groupby("attack_type").agg(scenarios=("scenario_id", "nunique"), units=("y_true", "size"), positive=("y_true", "sum")).reset_index()
    g["seed"] = s
    per.append(g)
pd.DataFrame(rows).to_csv(a.out / "test_birimleri_tohum.csv", index=False)
pp = pd.concat(per)
pp.to_csv(a.out / "test_birimleri_saldiri_tohum.csv", index=False)
m = pp.groupby("attack_type")[["scenarios", "units", "positive"]].mean().round(1)
m.to_csv(a.out / "test_birimleri_saldiri_ort.csv")
print(pd.read_csv(a.out / "test_birimleri_tohum.csv").to_string()); print(m.to_string())
print(pd.crosstab(d.attack_type, d.town, margins=True).to_string()); print(d.weather.value_counts().to_string())
