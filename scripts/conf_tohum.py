"""
H1-3: tohum (bolme) basina karisiklik sayilari, saldiri tipi x dedektor. Birim (istasyon, 1 s pencere); bir saldiri tipinin butun
senaryolarinin butun birimleri (durust istasyonlar dahil), Tablo S4 ile ayni tanim. Girdi: ayarli kosularin birim tahmin dosyalari.
Cikti: uzun tablo (dedektor, tohum, saldiri, TP, FP, FN, TN, F1) + tohumlar toplami (S4 ile karsilastirma icin).

  python scripts/conf_tohum.py --runs E/sonuc/v3/sel --manifest E/veri/v3_r1/manifest.csv --out OUT
"""
import argparse
from pathlib import Path

import pandas as pd


def counts(df):
    t, p = df.y_true.astype(int), df.y_pred.astype(int)
    tp, fp = int(((t == 1) & (p == 1)).sum()), int(((t == 0) & (p == 1)).sum())
    fn, tn = int(((t == 1) & (p == 0)).sum()), int(((t == 0) & (p == 0)).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, n_units=len(df), F1=f1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True, help="sel dizini (s42..s46 alt dizinleri)")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    att = pd.read_csv(a.manifest).set_index("scenario_id").attack_type
    rows = []
    for sd in sorted(a.runs.glob("s4?")):
        for f in sorted(sd.glob("pred_units_*_ayarli.csv.gz")):
            det = f.name[len("pred_units_"):-len("_ayarli.csv.gz")]
            df = pd.read_csv(f)
            df["attack_type"] = df.scenario_id.map(att)
            if df.attack_type.isna().any():
                raise SystemExit(f"HATA {f}: manifestte olmayan senaryo")
            for at, g in df.groupby("attack_type"):
                rows.append(dict(detector=det, seed=int(sd.name[1:]), attack_type=at, n_scenarios=g.scenario_id.nunique(), **counts(g)))
            rows.append(dict(detector=det, seed=int(sd.name[1:]), attack_type="ALL", n_scenarios=df.scenario_id.nunique(), **counts(df)))
    r = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    r.to_csv(a.out / "karisiklik_tohum.csv", index=False)
    s = r.groupby(["detector", "attack_type"])[["TP", "FP", "FN", "TN", "n_units"]].sum().reset_index()
    s["F1_mean_per_seed"] = r.groupby(["detector", "attack_type"]).F1.mean().values
    s.to_csv(a.out / "karisiklik_toplam.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
