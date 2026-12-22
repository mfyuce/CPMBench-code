"""
E9 anlamlilik : tohumlar (tekrarli senaryo bolmeleri) uzerinden eslesmis karsilastirma.

Her karsilastirma A - B icin, her tohumda ayni test birimlerinde ΔF1 hesaplanir. Raporlananlar:
  - tohum basina ΔF1 + senaryo bootstrap %95 GA;
  - ortalama ΔF1 icin tabakali senaryo bootstrap GA (her tohumun test senaryolari kendi icinde yeniden orneklenir,
    tohum ortalamasi alinir);
  - duzeltilmis yeniden ornekleme t-testi (Nadeau & Bengio 2003; bolmeler ortustugu icin varyans 1/k + n_test/n_train ile
    sisirilir), iki yanli p;
  - Wilcoxon isaretli sira (k = 5'te en kucuk iki yanli p 0.0625: tek basina anlamlilik veremez, yalniz yon tutarliligi).

  python scripts/e9_sig.py --root WORK/results_r1/e9 --out results_r1/e9/anlamlilik
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

KEY = ["scenario_id", "station_id", "window"]
SEEDS = [42, 43, 44, 45, 46]
# (ad, A dosyasi, B dosyasi) — dosya yollari tohum dizinine gore; {s} = tohum
FILES = {
    "LP-GNN ayarli": "sel/s{s}/pred_units_LP-GNN_ayarli.csv.gz",
    "LightGBM ayarli": "sel/s{s}/pred_units_LightGBM_ayarli.csv.gz",
    "XGBoost ayarli": "sel/s{s}/pred_units_XGBoost_ayarli.csv.gz",
    "LP-GNN ayarli, graf yok": "abl_e6/s{s}/pred_units_LP-GNN_ayarli_grafsiz.csv.gz",
    "LP-GNN ayarli, algi grafi": "abl_e6/s{s}/pred_units_LP-GNN_ayarli_algi.csv.gz",
    "LP-GNN varsayilan": "sel/s{s}/pred_units_LP-GNN_varsayilan.csv.gz",
    "LightGBM varsayilan": "sel/s{s}/pred_units_LightGBM_varsayilan.csv.gz",
    "LightGBM+komsu ayarli": "sel/s{s}/pred_units_LightGBM+komsu_ayarli.csv.gz",
    "XGBoost+komsu ayarli": "sel/s{s}/pred_units_XGBoost+komsu_ayarli.csv.gz",
    # E5 varyantlari, secilen ayar ve secilen yakinlik grafi (graf tohuma gore degisir: glob)
    "LP-GNN ayarli, ortalama toplayici": "ablasyon/s{s}/mean_proximity*.test.csv.gz",
    "LP-GNN ayarli, kenar ozniteligi yok": "ablasyon/s{s}/no_edge_attr_proximity*.test.csv.gz",
    "LP-GNN ayarli, GRU yok": "ablasyon/s{s}/gat_only_proximity*.test.csv.gz",
}
PAIRS = [
    ("LP-GNN ayarli", "LightGBM ayarli"),
    ("LP-GNN ayarli", "XGBoost ayarli"),
    ("LP-GNN ayarli", "LP-GNN ayarli, graf yok"),
    ("LP-GNN ayarli", "LP-GNN ayarli, algi grafi"),
    ("LP-GNN ayarli, graf yok", "LightGBM ayarli"),
    ("LP-GNN ayarli, algi grafi", "LP-GNN ayarli, graf yok"),
    ("LP-GNN ayarli", "LP-GNN varsayilan"),
    ("LightGBM ayarli", "LightGBM varsayilan"),
    # ek deney: tablosal + komsuluk ozetleri (ayni 24 deneme)
    ("LightGBM+komsu ayarli", "LightGBM ayarli"),
    ("XGBoost+komsu ayarli", "XGBoost ayarli"),
    ("LP-GNN ayarli", "LightGBM+komsu ayarli"),
    ("LP-GNN ayarli", "XGBoost+komsu ayarli"),
    # E5 varyant ablasyonu (secim sonrasi)
    ("LP-GNN ayarli", "LP-GNN ayarli, ortalama toplayici"),
    ("LP-GNN ayarli", "LP-GNN ayarli, kenar ozniteligi yok"),
    ("LP-GNN ayarli", "LP-GNN ayarli, GRU yok"),
]


def _counts(d, col):
    g = d.assign(tp=(d["y_true"] == 1) & (d[col] == 1), fp=(d["y_true"] == 0) & (d[col] == 1),
                 fn=(d["y_true"] == 1) & (d[col] == 0)).groupby("scenario_id")[["tp", "fp", "fn"]].sum()
    return g


def _f1(c):
    tp, fp, fn = c
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)


def load(root, name, s):
    pat = FILES[name].format(s=s)
    hits = sorted(Path(root).glob(pat))
    assert len(hits) == 1, (pat, hits)
    d = pd.read_csv(hits[0])
    return d[KEY + ["y_true", "y_pred"]]


def corrected_t(d, n_train, n_test):
    k = len(d)
    v = np.var(d, ddof=1)
    se = np.sqrt((1 / k + n_test / n_train) * v)
    t = np.mean(d) / se if se > 0 else np.inf
    return float(t), float(2 * stats.t.sf(abs(t), df=k - 1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--B", type=int, default=2000)
    p.add_argument("--n-train", type=int, default=352, help="egitim senaryo sayisi (70%)")
    p.add_argument("--n-test", type=int, default=77, help="test senaryo sayisi (15%)")
    a = p.parse_args(argv)
    rng = np.random.default_rng(0)
    a.out.mkdir(parents=True, exist_ok=True)
    # tohum basina ortak agirlik matrisi: ayni yeniden ornekleme tum karsilastirmalarda (eslesmis)
    W, cache = {}, {}
    rows, per_seed = [], []
    for A, Bn in PAIRS:
        if not all(sorted(Path(a.root).glob(FILES[n].format(s=s))) for n in (A, Bn) for s in SEEDS):
            print(f"atla (dosya yok): {A} - {Bn}")
            continue
        dseed, boot = [], np.zeros(a.B)
        for s in SEEDS:
            for n in (A, Bn):
                if (n, s) not in cache:
                    cache[(n, s)] = load(a.root, n, s)
            j = cache[(A, s)].merge(cache[(Bn, s)], on=KEY, suffixes=("_a", "_b"))
            assert (j["y_true_a"] == j["y_true_b"]).all()
            j = j.rename(columns={"y_true_a": "y_true"})
            ca, cb = _counts(j, "y_pred_a"), _counts(j, "y_pred_b")
            cb = cb.loc[ca.index]
            if s not in W:
                n = len(ca)
                W[s] = (list(ca.index), rng.multinomial(n, np.full(n, 1.0 / n), size=a.B))
            idx, w = W[s]
            assert list(ca.index) == idx
            obs = float(_f1([ca[k].sum() for k in ("tp", "fp", "fn")]) - _f1([cb[k].sum() for k in ("tp", "fp", "fn")]))
            bs = _f1([w @ ca[k].values for k in ("tp", "fp", "fn")]) - _f1([w @ cb[k].values for k in ("tp", "fp", "fn")])
            dseed.append(obs)
            boot += bs / len(SEEDS)
            per_seed.append({"A": A, "B": Bn, "seed": s, "dF1": obs, "lo": np.percentile(bs, 2.5),
                             "hi": np.percentile(bs, 97.5), "n_units": len(j)})
        d = np.array(dseed)
        t, pt = corrected_t(d, a.n_train, a.n_test)
        try:
            pw = float(stats.wilcoxon(d, alternative="two-sided").pvalue)
        except ValueError:
            pw = float("nan")
        rows.append({"A": A, "B": Bn, "mean_dF1": d.mean(), "std_dF1": d.std(ddof=1),
                     "boot_lo": np.percentile(boot, 2.5), "boot_hi": np.percentile(boot, 97.5),
                     "seeds_A_better": int((d > 0).sum()),
                     "seeds_ci_excl_0": int(sum(1 for r in per_seed[-len(SEEDS):] if r["lo"] > 0 or r["hi"] < 0)),
                     "corr_t": t, "p_corr_t": pt, "p_wilcoxon": pw})
    out = pd.DataFrame(rows)
    out.to_csv(a.out / "anlamlilik.csv", index=False)
    pd.DataFrame(per_seed).to_csv(a.out / "tohum_basina.csv", index=False)
    (a.out / "ayar.json").write_text(json.dumps({"B": a.B, "n_train": a.n_train, "n_test": a.n_test, "seeds": SEEDS}))
    with pd.option_context("display.width", 200):
        print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
