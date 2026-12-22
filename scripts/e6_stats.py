"""
E6: birim tahmin dokumlerinden (train_eval --unit window -> pred_units_<model>.csv.gz) istatistik.

- Model basina F1/P/R/AUC/AP + senaryo-kumeli bootstrap %95 GA (birimler bagimsiz SAYILMAZ; McNemar yerine).
- Referans modele gore eslestirilmis fark (ayni yeniden orneklenmis senaryolar, ortak birimler).
- Saldiri basina (senaryo tipi): F1, recall, AUC, AP (+ GA); benign-only senaryolarda FPR.
- Kirilimlar (manifest/scenarios.csv verilirse): saldirgan orani, kasaba, hava.
- Birden cok kosu dizini (tohum/kat) verilirse: kosular arasi ortalama +- std.

  python scripts/e6_stats.py --runs R1 [R2 ...] --manifest D/v3/manifest.csv --scenarios D/scenarios.csv \
      --ref LightGBM --out results_r1/e6
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score)

KEY = ["scenario_id", "station_id", "window"]


def _safe(fn, y, s):
    try:
        if len(np.unique(y)) < 2:
            return np.nan
        return float(fn(y, s))
    except ValueError:
        return np.nan


def metrics(d: pd.DataFrame) -> dict:
    y, p = d["y_true"].values, d["y_pred"].values
    s = d["p_attack"].values if "p_attack" in d and d["p_attack"].notna().all() else None
    m = {"n": len(d), "F1": f1_score(y, p, zero_division=0),
         "Precision": precision_score(y, p, zero_division=0), "Recall": recall_score(y, p, zero_division=0)}
    m["AUC"] = _safe(roc_auc_score, y, s) if s is not None else np.nan
    m["AP"] = _safe(average_precision_score, y, s) if s is not None else np.nan
    return m


def cluster_bootstrap(d: pd.DataFrame, fn, B: int, rng: np.random.Generator):
    """Senaryo kumeli bootstrap: senaryolar yerine konarak orneklenir. fn(df) -> dict."""
    groups = {k: g for k, g in d.groupby("scenario_id", sort=False)}
    sids = np.array(list(groups))
    out = []
    for _ in range(B):
        pick = rng.choice(sids, size=len(sids), replace=True)
        out.append(fn(pd.concat([groups[s] for s in pick], ignore_index=True)))
    return pd.DataFrame(out)


def ci(series: pd.Series):
    v = series.dropna().values
    if len(v) == 0:
        return (np.nan, np.nan)
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))


def _scen_counts(d: pd.DataFrame, pred_col="y_pred", true_col="y_true"):
    """Senaryo basina (tp, fp, fn) — F1/P/R bootstrap'i icin yeterli istatistik."""
    g = d.assign(tp=(d[true_col] == 1) & (d[pred_col] == 1), fp=(d[true_col] == 0) & (d[pred_col] == 1),
                 fn=(d[true_col] == 1) & (d[pred_col] == 0)).groupby("scenario_id")[["tp", "fp", "fn"]].sum()
    return g


def _f1(tp, fp, fn):
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)


def fast_boot(counts_list, B, rng):
    """Ortak senaryo kumesi uzerinde ayni yeniden ornekleme (multinomial agirlik) ile her sayac kumesi icin
    F1/P/R dagilimi. counts_list: ayni indexli DataFrame'ler. Doner: [ {F1, Precision, Recall: array(B)} ]."""
    n = len(counts_list[0])
    W = rng.multinomial(n, np.full(n, 1.0 / n), size=B)          # (B, n)
    out = []
    for c in counts_list:
        tp, fp, fn = (W @ c[k].values.astype(float) for k in ("tp", "fp", "fn"))
        out.append({"F1": _f1(tp, fp, fn),
                    "Precision": np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0),
                    "Recall": np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0.0)})
    return out


def load_run(run: Path) -> dict:
    preds = {}
    for f in sorted(glob.glob(str(run / "pred_units_*.csv.gz"))):
        name = Path(f).name[len("pred_units_"):-len(".csv.gz")]
        preds[name] = pd.read_csv(f)
    return preds


def attach_meta(d, manifest, scen):
    if manifest is not None:
        d = d.merge(manifest[["scenario_id", "attack_type", "attacker_ratio"]], on="scenario_id", how="left")
    if scen is not None:
        d = d.merge(scen[["scenario_id", "town", "weather"]], on="scenario_id", how="left")
    return d


def analyse_run(preds: dict, ref: str, B: int, seed: int, manifest, scen) -> dict:
    rng = np.random.default_rng(seed)
    res = {"models": {}, "paired_vs_ref": {}, "per_attack": {}, "breakdown": {}}
    for name, d in preds.items():
        d = attach_meta(d, manifest, scen)
        m = metrics(d)
        fb = fast_boot([_scen_counts(d)], B, rng)[0]                       # F1/P/R: B tekrar, hizli
        bs = cluster_bootstrap(d, lambda x: {k: v for k, v in metrics(x).items() if k in ("AUC", "AP")},
                               max(1, B // 5), rng)                         # AUC/AP: B/5 tekrar
        res["models"][name] = {k: (m[k], *ci(pd.Series(fb[k]))) for k in ("F1", "Precision", "Recall")}
        res["models"][name].update({k: (m[k], *ci(bs[k])) for k in ("AUC", "AP")})
        res["models"][name]["n_units"] = m["n"]
        res["models"][name]["n_scenarios"] = int(d["scenario_id"].nunique())
        if "attack_type" in d:
            pa = {}
            for a, g in d.groupby("attack_type"):
                mm = metrics(g)
                if a == "benign_only":
                    pa[a] = {"FPR": float(np.mean(g["y_pred"] == 1)), "n": len(g)}
                else:
                    pa[a] = {k: mm[k] for k in ("F1", "Recall", "AUC", "AP", "n")}
            res["per_attack"][name] = pa
            br = {}
            for col in ("attacker_ratio", "town", "weather"):
                if col in d:
                    br[col] = {str(k): metrics(g)["F1"] for k, g in d.groupby(col)}
            res["breakdown"][name] = br
    if ref in preds:
        r = preds[ref][KEY + ["y_true", "y_pred"]]
        for name, d in preds.items():
            if name == ref:
                continue
            j = d[KEY + ["y_true", "y_pred"]].merge(r, on=KEY, suffixes=("", "_ref"))
            if len(j) == 0:
                continue
            obs = (f1_score(j["y_true"], j["y_pred"], zero_division=0)
                   - f1_score(j["y_true_ref"], j["y_pred_ref"], zero_division=0))
            ca, cb = _scen_counts(j), _scen_counts(j, "y_pred_ref", "y_true_ref")
            fa, fbb = fast_boot([ca, cb.loc[ca.index]], B, rng)
            bs = {"dF1": pd.Series(fa["F1"] - fbb["F1"])}
            lo, hi = ci(bs["dF1"])
            res["paired_vs_ref"][name] = {"dF1": obs, "lo": lo, "hi": hi, "n_common_units": len(j),
                                          "p_two_sided": float(2 * min((bs["dF1"] <= 0).mean(),
                                                                       (bs["dF1"] >= 0).mean()))}
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, type=Path)
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--scenarios", type=Path, default=None, help="uretim manifesti (town, weather)")
    p.add_argument("--ref", default="LightGBM")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    manifest = pd.read_csv(a.manifest) if a.manifest else None
    scen = pd.read_csv(a.scenarios) if a.scenarios else None
    a.out.mkdir(parents=True, exist_ok=True)
    per_run = {}
    for run in a.runs:
        per_run[str(run)] = analyse_run(load_run(run), a.ref, a.bootstrap, a.seed, manifest, scen)
    (a.out / "e6_stats.json").write_text(json.dumps(per_run, indent=1, default=float))
    rows = []
    for run, res in per_run.items():
        for name, m in res["models"].items():
            row = {"run": run, "model": name, "n_units": m["n_units"], "n_scenarios": m["n_scenarios"]}
            for k in ("F1", "Precision", "Recall", "AUC", "AP"):
                row[k], row[k + "_lo"], row[k + "_hi"] = m[k]
            pr = res["paired_vs_ref"].get(name)
            if pr:
                row.update({"dF1_vs_ref": pr["dF1"], "dF1_lo": pr["lo"], "dF1_hi": pr["hi"], "p_dF1": pr["p_two_sided"]})
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(a.out / "e6_models.csv", index=False)
    if len(a.runs) > 1:
        agg = t.groupby("model")[["F1", "Precision", "Recall", "AUC", "AP"]].agg(["mean", "std"])
        agg.to_csv(a.out / "e6_across_runs.csv")
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
