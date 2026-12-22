"""
E9 takip: alici merkezli yakinlik grafi sonuclarinin ozeti (kanal x aile; 5 tohum).

Her kanal ve tohumda aileler ayni birimlerde (senaryo, alici, gonderici, pencere) eslesir. Cift basina tohum ΔF1, senaryo
bootstrap'i (alicilar senaryoyla birlikte yeniden orneklenir) %95 GA ve tohumlar uzerinde duzeltilmis yeniden ornekleme t-testi.

  python scripts/e9_rx_table.py --root WORK/results_r1/e9_rx --out results_r1/e9_rx
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from e9_rx import NAME, RKEY
from e9_sig import SEEDS, _counts, _f1, corrected_t

KANAL = ("ideal", "orta", "kotu")
PAIRS = [("lp", "lgbm_rxf"), ("lp", "lgbm_nbr_rxf"), ("lgbm_nbr_rxf", "lgbm_rxf"), ("lp", "lgbm_nbr")]


def aileler(root):
    """Egitilen aileler: PAIRS'tekiler zorunlu; digerleri hic kosulmadiysa atlanir (not dusulur), yarim kaldiysa hata."""
    need, out = {f for pr in PAIRS for f in pr}, []
    for fam in NAME:
        eksik = [f"{ch}/s{s}" for ch in KANAL for s in SEEDS if not (root / ch / f"s{s}" / f"{fam}.json").exists()]
        if not eksik:
            out.append(fam)
        elif fam in need or len(eksik) < len(KANAL) * len(SEEDS):
            raise SystemExit(f"HATA {fam}: eksik {eksik}")
        else:
            print(f"NOT: {fam} ({NAME[fam]}) bu kosuda egitilmedi, tabloda yok")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--B", type=int, default=2000)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    f1, cmp = [], []
    fams = aileler(a.root)
    for ch in KANAL:
        per = {}
        for s in SEEDS:
            d = a.root / ch / f"s{s}"
            preds = {}
            for fam in fams:
                name = NAME[fam]
                j = json.loads((d / f"{fam}.json").read_text())
                f1.append({"kanal": ch, "tohum": s, "aile": name, "test_F1": j["test_F1"], "n_birim": j["n_test_units"]})
                preds[fam] = pd.read_csv(d / f"pred_units_{name}.csv.gz")[RKEY + ["y_true", "y_pred"]]
            for fa, fb in PAIRS:
                m = preds[fa].merge(preds[fb], on=RKEY, suffixes=("_a", "_b"))
                assert len(m) == len(preds[fa]) == len(preds[fb]) and (m["y_true_a"] == m["y_true_b"]).all()
                m = m.rename(columns={"y_true_a": "y_true"})
                ca = _counts(m, "y_pred_a")
                cb = _counts(m, "y_pred_b").loc[ca.index]
                n = len(ca)
                w = rng.multinomial(n, np.full(n, 1.0 / n), size=a.B)
                bs = _f1([w @ ca[k].values for k in ("tp", "fp", "fn")]) - _f1([w @ cb[k].values for k in ("tp", "fp", "fn")])
                dd = float(_f1([ca[k].sum() for k in ("tp", "fp", "fn")]) - _f1([cb[k].sum() for k in ("tp", "fp", "fn")]))
                per.setdefault((fa, fb), []).append((dd, *np.percentile(bs, [2.5, 97.5])))
        for (fa, fb), v in per.items():
            d = np.array([x[0] for x in v])
            t, pv = corrected_t(d, 352, 77)
            cmp.append({"kanal": ch, "A": NAME[fa], "B": NAME[fb], "dF1_ort": d.mean(), "dF1_min": d.min(), "dF1_max": d.max(),
                        "A_onde": int((d > 0).sum()), "p_duz_t": pv,
                        "tohum_GA": "; ".join(f"{x[0]:+.3f} [{x[1]:+.3f},{x[2]:+.3f}]" for x in v)})
    f1 = pd.DataFrame(f1)
    tab = f1.groupby(["kanal", "aile"])["test_F1"].agg(["mean", "std", "min", "max"]).reset_index()
    tab.to_csv(a.out / "rx_ozet.csv", index=False)
    f1.to_csv(a.out / "rx_tohum.csv", index=False)
    cmp = pd.DataFrame(cmp)
    cmp.to_csv(a.out / "rx_karsilastirma.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 200):
        print(tab.round(3).to_string(index=False))
        print(cmp.drop(columns="tohum_GA").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
