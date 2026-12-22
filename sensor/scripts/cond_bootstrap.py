"""Kosul farki icin eslesik senaryo bootstrap'i (S5 D2 egitimi).

Girdi: <kok>/<kosul>/sel/s<tohum>/pred_units_*.csv.gz (scenario_id, y_true, y_pred).
Ayni test senaryolari dort kosulda da var; her yeniden ornekte senaryolar
(tum kosullar ve tohumlar icin ayni) yerine koyarak cekilir, her tohumda F1
hesaplanir, tohum ortalamasi alinir ve kosul - gunduz farki kaydedilir.
Cikti: fark, %95 guven araligi, iki yonlu p (farkin 0'i asma orani x2).
--model AD: pred_units_<AD>.csv.gz (varsayilan: dizindeki tek pred_units_*).
--vs AD: kosul farki yerine ayni kosulda model farki (model - vs), ayni yeniden orneklerle.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def counts(df, scen):
    g = df.assign(tp=(df.y_true == 1) & (df.y_pred == 1),
                  fp=(df.y_true == 0) & (df.y_pred == 1),
                  fn=(df.y_true == 1) & (df.y_pred == 0)).groupby("scenario_id")[["tp", "fp", "fn"]].sum()
    return g.reindex(scen, fill_value=0).to_numpy(float)


def f1(c):  # c: (..., 3) tp fp fn
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--conds", default="day,night,rain,fog")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--rng", type=int, default=0)
    ap.add_argument("--model", default=None)
    ap.add_argument("--vs", default=None)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    seeds, conds = a.seeds.split(","), a.conds.split(",")

    def load(model):
        pat = f"pred_units_{model}.csv.gz" if model else "pred_units_*.csv.gz"
        out = {}
        for c in conds:
            for s in seeds:
                fs = sorted((a.root / c / "sel" / f"s{s}").glob(pat))
                if len(fs) != 1:
                    raise SystemExit(f"{c}/s{s}: {pat} icin {len(fs)} dosya")
                out[c, s] = pd.read_csv(fs[0])
        return out

    tabs = load(a.model)
    ref = load(a.vs) if a.vs else None
    scen = sorted(set().union(*(t.scenario_id.unique() for t in tabs.values())))

    def stack(t):
        return np.stack([np.stack([counts(t[c, s], scen) for s in seeds]) for c in conds])  # cond, seed, scen, 3

    g = np.random.default_rng(a.rng)
    idx = g.integers(len(scen), size=(a.B, len(scen)))
    W = np.stack([np.bincount(r, minlength=len(scen)) for r in idx]).astype(float)  # B, scen

    def bp(C):
        return f1(np.einsum("bk,cskj->bcsj", W, C)).mean(-1), f1(C.sum(2)).mean(-1)  # (B, cond), (cond,)

    boot, point = bp(stack(tabs))
    if ref is not None:
        rboot, rpoint = bp(stack(ref))
    rows = []
    for i, c in enumerate(conds):
        if ref is None:
            d, dp, same = boot[:, i] - boot[:, 0], point[i] - point[0], i == 0
        else:
            d, dp, same = boot[:, i] - rboot[:, i], point[i] - rpoint[i], False
        p = 1.0 if same else min(1.0, 2 * min((d >= 0).mean(), (d <= 0).mean()))
        r = dict(condition=c, F1_mean=point[i])
        if ref is not None:
            r["F1_vs"] = rpoint[i]
        r.update({("diff_vs_" + (a.vs or "day")): dp, "ci_lo": np.quantile(d, 0.025), "ci_hi": np.quantile(d, 0.975),
                  "p_two": p, "n_scen": len(scen), "B": a.B})
        rows.append(r)
    out = pd.DataFrame(rows)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if a.out:
        out.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
