"""
K4 (H2-2d, H2-6, H2-9): birim tahmin dokumlerinden, dedektor x saldiri basina F1/AUC/AP + senaryo-kumeli bootstrap GA ve tespit suresi.

Tohum basina hesaplanir, tohum ortalamasi alinir. GA: her yeniden orneklemede her tohumun test senaryolari kendi icinde (saldiri tipi
katmaninda) yeniden orneklenir, sonra tohum ortalamasi. Tespit suresi: saldirgan istasyonun ilk saldiri penceresinden ilk
isaretlendigi pencereye kadar gecen sure (s, ayni pencere = 1 s; 1 s cozunurluk); hic isaretlenmeyen ayrica `missed_stations`.

  python scripts/k4_attack_stats.py --runs R/sel/s42 ... R/sel/s46 --manifest D/manifest.csv --out results/k4
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def _m(y, p, s):
    two = len(np.unique(y)) == 2
    return (f1_score(y, p, zero_division=0), roc_auc_score(y, s) if two else np.nan,
            average_precision_score(y, s) if two else np.nan)


def delays(d):
    out = []
    for _, g in d[d["y_true"] == 1].groupby(["scenario_id", "station_id"]):
        hit = g.loc[g["y_pred"] == 1, "window"]
        out.append(np.nan if hit.empty else float(hit.min() - g["window"].min() + 1))
    return out


def analyse(runs, manifest, B=500, seed=0):
    """runs: {tohum: {model: DataFrame}} -> satirlar."""
    att = dict(zip(manifest["scenario_id"], manifest["attack_type"]))
    models = sorted(set.intersection(*(set(r) for r in runs.values())))
    rng, rows = np.random.default_rng(seed), []
    for m in models:
        ds = {s: r[m].assign(attack=r[m]["scenario_id"].map(att)) for s, r in runs.items()}
        for a in sorted(set(att.values())):
            parts = []
            for d in ds.values():
                g = d[d["attack"] == a]
                if len(g):
                    parts.append([(x["y_true"].values, x["y_pred"].values, x["p_attack"].values)
                                  for _, x in g.groupby("scenario_id")])
            if not parts:
                continue
            row = {"model": m, "attack": a, "n_seeds": len(parts), "mean_test_scenarios": np.mean([len(p) for p in parts])}

            def stat(pick):
                v = []
                for p, ix in zip(parts, pick):
                    y, yp, sc = (np.concatenate([p[i][k] for i in ix]) for k in range(3))
                    v.append((np.mean(yp == 1),) if a == "benign_only" else _m(y, yp, sc))
                return np.nanmean(v, axis=0)
            names = ["FPR"] if a == "benign_only" else ["F1", "AUC", "AP"]
            obs = stat([range(len(p)) for p in parts])
            bs = np.array([stat([rng.integers(0, len(p), len(p)) for p in parts]) for _ in range(B)])
            for k, n in enumerate(names):
                row[n], row[n + "_lo"], row[n + "_hi"] = obs[k], *np.nanpercentile(bs[:, k], [2.5, 97.5])
            if a != "benign_only":
                t = np.array([x for d in ds.values() for x in delays(d[d["attack"] == a])])
                row["missed_stations"] = np.isnan(t).mean()
                if (~np.isnan(t)).any():
                    row["delay_median_s"], row["delay_p90_s"] = np.nanmedian(t), np.nanpercentile(t, 90)
            rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    from e6_stats import load_run
    t = analyse({str(r): load_run(r) for r in a.runs}, pd.read_csv(a.manifest), a.bootstrap)
    a.out.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out / "k4_saldiri.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
