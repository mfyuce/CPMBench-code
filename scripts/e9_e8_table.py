"""
E9 takibi: E8 (genelleme) ayarlarinda uzlasi yapilandirmalarinin ozeti.

Her ayar (tutulan kasaba/hava, siddet/aralik varyantlari) tek bolme: aile basina test F1 ve eslesmis senaryo bootstrap'i ile
LP-GNN - (LightGBM, XGBoost, +komsu) ΔF1 %95 GA.

  python scripts/e9_e8_table.py --root WORK/results_r1/e9/e8 --out results_r1/e9/e8
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from e9_sig import KEY, _counts, _f1

FAM = {"lp": "LP-GNN", "lgbm": "LightGBM", "xgb": "XGBoost", "lgbm_nbr": "LightGBM+komsu", "xgb_nbr": "XGBoost+komsu"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--B", type=int, default=2000)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows, cfg = [], {}
    for d in sorted(x for x in a.root.iterdir() if (x / "lp.json").exists()):
        r = {"ayar": d.name}
        preds = {}
        for f, name in FAM.items():
            j = json.loads((d / f"{f}.json").read_text())
            r[name] = j["test_F1"]
            cfg[f] = j["trial"]
            preds[name] = pd.read_csv(d / f"pred_units_{name}.csv.gz")[KEY + ["y_true", "y_pred"]]
        lp = preds["LP-GNN"]
        for name in ("LightGBM", "XGBoost", "LightGBM+komsu", "XGBoost+komsu"):
            m = lp.merge(preds[name], on=KEY, suffixes=("_a", "_b"))
            assert len(m) == len(lp) and (m["y_true_a"] == m["y_true_b"]).all()
            m = m.rename(columns={"y_true_a": "y_true"})
            ca, cb = _counts(m, "y_pred_a"), _counts(m, "y_pred_b").loc[_counts(m, "y_pred_a").index]
            n = len(ca)
            w = rng.multinomial(n, np.full(n, 1.0 / n), size=a.B)
            bs = _f1([w @ ca[k].values for k in ("tp", "fp", "fn")]) - _f1([w @ cb[k].values for k in ("tp", "fp", "fn")])
            r[f"dLP-{name}"] = r["LP-GNN"] - r[name]
            r[f"dLP-{name}_lo"], r[f"dLP-{name}_hi"] = np.percentile(bs, [2.5, 97.5])
        r["n_test_senaryo"] = n
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(a.out / "e8_ozet.csv", index=False)
    (a.out / "uzlasi_denemeleri.json").write_text(json.dumps(cfg))
    with pd.option_context("display.width", 250):
        print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
