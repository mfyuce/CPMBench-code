"""
H2-9 [5] capraz veri raporu: kol x dedektor x tohum icin genel F1, AUC, AP ve etiket basina sonuc; atilan pay.
Birim (istasyon, 1 s) tahminleri e8 ciktisindan; etiket istasyon basina annotation'dan (gonderende sabit, 0/724 degisen).
Etiket basina: F1 (yalniz o etiket + benign birimler), duyarlilik (o etiketin birimlerinde). Saldirisiz birimde FPR.

  python scripts/ref5_rapor.py --kol ic=E19/sonuc:ic_s --kol capraz=E19/sonuc:capraz_s --kol ic_tam=E20/sonuc:ic_tam_s \
      --kol capraz_tam=E20/sonuc:capraz_tam_s --veri E19/veri/ref5b E20/veri/ref5c --out OUT
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

SEEDS = (42, 43, 44, 45, 46)


def labels(dirs):
    m = {}
    for d in dirs:
        for f in Path(d).glob("*.ann.jsonl"):
            sid = f.name[:-len(".ann.jsonl")]
            for line in open(f):
                a = json.loads(line)
                m[(sid, a["stationID"])] = a["label"]
    return pd.Series(m, name="label")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kol", action="append", required=True, help="ad=sonuc_dizini:onek")
    ap.add_argument("--veri", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    lab = labels(a.veri)
    rows, per = [], []
    for k in a.kol:
        name, rest = k.split("=", 1)
        root, pre = rest.rsplit(":", 1)
        for s in SEEDS:
            for f in sorted((Path(root) / f"{pre}{s}").glob("pred_units_*.csv.gz")):
                det = f.name[len("pred_units_"):-len(".csv.gz")]
                df = pd.read_csv(f)
                df["label"] = [lab.get((sc, st)) for sc, st in zip(df.scenario_id, df.station_id)]
                if df.label.isna().any():
                    raise SystemExit(f"HATA {f}: etiketsiz birim {int(df.label.isna().sum())}")
                y, p, yp = df.y_true.values, df.p_attack.values, df.y_pred.values
                rows.append(dict(kol=name, dedektor=det, tohum=s, n_birim=len(df), n_poz=int(y.sum()),
                                 F1=f1_score(y, yp, zero_division=0), AUC=roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan,
                                 AP=average_precision_score(y, p) if y.sum() else np.nan,
                                 FPR=float(yp[df.label == "benign"].mean())))
                for L, g in df.groupby("label"):
                    if L == "benign":
                        continue
                    sub = df[df.label.isin([L, "benign"])]
                    per.append(dict(kol=name, dedektor=det, tohum=s, etiket=L, n_birim=len(g),
                                    F1=f1_score(sub.y_true, sub.y_pred, zero_division=0), duyarlilik=float(g.y_pred.mean())))
    r, q = pd.DataFrame(rows), pd.DataFrame(per)
    a.out.mkdir(parents=True, exist_ok=True)
    r.to_csv(a.out / "ref5_tohum.csv", index=False)
    q.to_csv(a.out / "ref5_etiket_tohum.csv", index=False)
    oz = r.groupby(["kol", "dedektor"]).agg(F1=("F1", "mean"), F1_sd=("F1", "std"), AUC=("AUC", "mean"), AP=("AP", "mean"),
                                           FPR=("FPR", "mean"), n_birim=("n_birim", "mean"), n_tohum=("F1", "size")).reset_index()
    oz.to_csv(a.out / "ref5_ozet.csv", index=False)
    eo = q.groupby(["kol", "dedektor", "etiket"]).agg(F1=("F1", "mean"), F1_sd=("F1", "std"), duyarlilik=("duyarlilik", "mean"),
                                                     n_birim=("n_birim", "mean")).reset_index()
    eo.to_csv(a.out / "ref5_etiket_ozet.csv", index=False)
    print(oz.round(3).to_string(index=False))
    print(eo.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
