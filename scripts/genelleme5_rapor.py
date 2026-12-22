"""
Genelleme ayarlari 5 tohum ozeti (scripts/genelleme5.sh ciktisi): ayar x dedektor ortalama ± sd, LP-GNN eksi LightGBM+komsu farki,
duzeltilmis yeniden ornekleme t (Nadeau-Bengio; 504 senaryo -> 352 egitim / 77 test, e9_sig.corrected_t), tohum tablosu CSV.
e15_r1'de olan tohumlar (42; sev05'te 42-44) icin test F1'in birebir ayni olup olmadigini yazar (F1 tam esit, esik 1e-9 icinde: agac esiginde kayan nokta toplama sirasi farki ~1e-15).

  python scripts/genelleme5_rapor.py --run WORK/e22_gen5/sonuc --ref WORK/e15_r1/sonuc/e8 --out results/r1/genelleme_5tohum
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from e9_sig import corrected_t

AYAR = {"duty55": "5 s on / 5 s off", "mixed": "two attack types", "sev20": "severity 2", "sev05": "severity 0.5"}
FAM = {"lp": "LP-GNN", "lgbm_nbr": "LightGBM+komsu", "lgbm": "LightGBM"}
SEEDS = (42, 43, 44, 45, 46)
N_TRAIN, N_TEST = 352, 77


def ref_name(v, s):
    return f"v3_{v}" if s == 42 else f"v3_{v}_s{s}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    rows, chk = [], []
    for v in AYAR:
        for s in SEEDS:
            for f in FAM:
                r = json.load(open(a.run / f"v3_{v}_s{s}" / f"{f}.json"))
                rows.append(dict(ayar=v, seed=s, family=f, F1=r["test_F1"], thr=r["threshold"], n=r["n_test_units"]))
                p = a.ref / ref_name(v, s) / f"{f}.json"
                if p.exists():
                    q = json.load(open(p))
                    chk.append(dict(ayar=v, seed=s, family=f, F1=r["test_F1"], F1_e15=q["test_F1"],
                                    ayni=bool(r["test_F1"] == q["test_F1"] and abs(r["threshold"] - q["threshold"]) < 1e-9),
                                    esik_farki=r["threshold"] - q["threshold"]))
    t = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out / "genelleme_5tohum.csv", index=False)
    c = pd.DataFrame(chk)
    c.to_csv(a.out / "e15_kontrol.csv", index=False)
    oz = []
    for v, lab in AYAR.items():
        w = t[t.ayar == v].pivot(index="seed", columns="family", values="F1")
        d = (w["lp"] - w["lgbm_nbr"]).values
        tt, p = corrected_t(d, N_TRAIN, N_TEST)
        oz.append({"ayar": v, "aciklama": lab,
                   **{f"{FAM[f]}_ort": w[f].mean() for f in FAM}, **{f"{FAM[f]}_sd": w[f].std(ddof=1) for f in FAM},
                   "fark_LP-komsu": d.mean(), "fark_sd": d.std(ddof=1), "LP_onde": int((d > 0).sum()), "t": tt, "p": p})
    oz = pd.DataFrame(oz)
    oz.to_csv(a.out / "genelleme_ozet.csv", index=False)
    print(oz.round(4).to_string(index=False))
    print(f"e15_r1 kontrolu: {int(c.ayni.sum())}/{len(c)} birebir")
    if not c.ayni.all():
        print(c[~c.ayni].to_string(index=False))


if __name__ == "__main__":
    main()
