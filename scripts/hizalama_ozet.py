"""
Hizalama deneylerinin puanlamasi: kollar A, B, C, D ve karsilastirildiklari eski kosular. Olcutler onset_ozet.olc
(pencere >= 6); ek olarak F1_tum (butun pencereler, ana tablodaki tanim). Fark: tohum esli, duzeltilmis t, %95 GA ayni varyansla.
Karar yalniz A'da, replay F1 farki LP - LightGBM+komsu.

  python scripts/hizalama_ozet.py --r1 ~/cpmbench_r1 --m ~/cpmbench_r1/hizalama_20261222 --out M/ozet
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                             # noqa: E402
import pandas as pd                                            # noqa: E402
from scipy import stats                                        # noqa: E402
from sklearn.metrics import f1_score                           # noqa: E402

from e9_sig import corrected_t                                 # noqa: E402
from inject_offline import WARMUP_TICKS                        # noqa: E402
from onset_ozet import AD, olc                                 # noqa: E402

SEEDS = [42, 43, 44, 45, 46]
N_TR, N_TE = 352, 77
# (kol, model) - (kol, model)
FARK = [("A", "lp", "A", "lgbm_nbr"), ("C", "lp", "C", "lgbm_nbr"),
        ("B_rast", "lp", "rast", "lp"), ("B_rast", "lp", "rast", "lgbm_nbr"), ("B_ana", "lp", "ana", "lp"), ("B_ana", "lp", "ana", "lgbm_nbr"),
        ("D", "lp", "ana", "lp"), ("D", "lgbm", "ana", "lgbm"), ("D", "lgbm_nbr", "ana", "lgbm_nbr"), ("D", "lp", "D", "lgbm_nbr"),
        ("ana", "lp", "ana", "lgbm_nbr"), ("rast", "lp", "rast", "lgbm_nbr")]


def ga(x, n_tr=N_TR, n_te=N_TE):
    """%95 GA, corrected_t ile ayni varyans duzeltmesi."""
    h = stats.t.ppf(.975, len(x) - 1) * np.std(x, ddof=1) * np.sqrt(1 / len(x) + n_te / n_tr)
    return np.mean(x) - h, np.mean(x) + h


def karar(ort, p, ust):
    if ort >= 0.20 and p < 0.05:
        return "1: ondelik, sicramanin okunan tike denk gelmesine bagli; sabit zamani ezberleme gerekli aciklama degil"
    if ust < 0.20:
        return "2: hizalama ondeligi geri getirmiyor"
    return "3: ayirt edilemedi"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--r1", type=Path, required=True)
    p.add_argument("--m", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    ana, rast = a.r1 / "e15_r1/veri/v3_r1", a.r1 / "onset_20261222/veri/v3_onset"
    KOL = {"ana": (a.r1 / "e15_r1/sonuc/v3/sel", ana, AD), "rast": (a.r1 / "onset_20261222/sonuc/sel", rast, AD),
           "A": (a.m / "sonuc/A/sel", a.m / "veri/v3_onset10", ("lp", "lgbm_nbr")), "C": (a.m / "sonuc/C/sel", a.m / "veri/v3_t55", ("lp", "lgbm_nbr")),
           "B_rast": (a.m / "sonuc/B_rast/sel", rast, ("lp",)), "B_ana": (a.m / "sonuc/B_ana/sel", ana, ("lp",)),
           "D": (a.m / "sonuc/D/sel", ana, AD)}
    rows, birim = [], {}
    for kol, (sel, veri, modeller) in KOL.items():
        if not sel.exists():
            print("yok:", kol)
            continue
        man = pd.read_csv(veri / "manifest.csv").set_index("scenario_id")
        if "onset" not in man:
            man["onset"] = WARMUP_TICKS
        for s in SEEDS:
            for m in modeller:
                t = pd.read_csv(sel / f"s{s}" / f"pred_units_{AD[m]}_ayarli.csv.gz")
                k = t[["scenario_id", "station_id", "window", "y_true"]].sort_values(["scenario_id", "station_id", "window"]).reset_index(drop=True)
                assert k.equals(birim.setdefault((veri, s), k)), f"{kol} s{s} {m}: birimler farkli"
                rows.append({"kol": kol, "seed": s, "model": m, **olc(t, man), "F1_tum": f1_score(t["y_true"], t["y_pred"])})
    d = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    d.round(4).to_csv(a.out / "tohum.csv", index=False)
    say = [c for c in d.columns if c not in ("kol", "seed", "model") and not c.startswith("n")]
    print(d.groupby(["kol", "model"], sort=False)[say].mean().round(3).T.to_string())
    f = []
    for k1, m1, k2, m2 in FARK:
        x1, x2 = (d[(d["kol"] == k) & (d["model"] == m)].set_index("seed") for k, m in ((k1, m1), (k2, m2)))
        if not (len(x1) and len(x2)):
            continue
        for c in say:
            x = (x1[c] - x2[c]).values
            if np.isnan(x).any():
                continue
            lo, hi = ga(x)
            f.append({"fark": f"{k1}/{m1} - {k2}/{m2}", "olcut": c, "ort": x.mean(), "p": corrected_t(x, N_TR, N_TE)[1], "ga_alt": lo, "ga_ust": hi,
                      "tohumlar": x.round(3).tolist()})
    f = pd.DataFrame(f)
    f.round(4).to_csv(a.out / "fark.csv", index=False)
    print(f[f["olcut"].isin(["replay", "F1", "F1_sybilsiz", "FPR_saldirisiz"]) | f["fark"].str.startswith("D/")].round(3).to_string(index=False))
    r = f[(f["fark"] == "A/lp - A/lgbm_nbr") & (f["olcut"] == "replay")]
    if len(r):
        r = r.iloc[0]
        s = f"KARAR (A, replay): fark {r['ort']:+.3f}, p={r['p']:.4f}, GA [{r['ga_alt']:+.3f}, {r['ga_ust']:+.3f}] -> {karar(r['ort'], r['p'], r['ga_ust'])}"
        (a.out / "karar.txt").write_text(s + "\n")
        print(s)


if __name__ == "__main__":
    main()
