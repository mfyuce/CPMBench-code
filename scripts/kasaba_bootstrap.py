"""
Tablo XI kasaba satirlari: LP-GNN eksi LightGBM+komsu farki icin senaryo bootstrap'i ve fark/p sutununun yeniden hesabi.

Ana tablonun betiginden (e9_sig.py) tek fark: orada her tohumun test senaryolari baskadir ve agirliklar tohum basina ayri cekilir.
Kasaba disarida deneyinde test kumesi bes tohumda AYNI oldugu icin asil aralik ("ortak") ayni senaryo ornegini iki modele ve bes
tohuma birlikte uygular; tohum basina ayri cekim ("ayri") senaryo oynakligini tohumlar uzerinden ortalayip araligi daraltir, kiyas
icin yazilir. F1 tohum basina hesaplanir, sonra ortalanir. B = 2000, rng tohumu 0.

  python scripts/kasaba_bootstrap.py --root ~/cpmbench_r1/e17_town/sonuc --out results/r1/kasaba_5tohum/kasaba_bootstrap.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from e9_sig import KEY, SEEDS, _counts, _f1, corrected_t

N_ALL = 504
C = ("tp", "fp", "fn")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args(argv)
    rows = []
    for town in ("Town04", "Town05", "Town10HD"):
        cnt = {}
        for s in SEEDS:
            d = [pd.read_csv(a.root / f"holdout_town_{town}_s{s}" / f"pred_units_{m}.csv.gz")[KEY + ["y_true", "y_pred"]]
                 for m in ("LP-GNN", "LightGBM+komsu")]
            j = d[0].merge(d[1], on=KEY, suffixes=("_a", "_b"), validate="one_to_one")
            assert len(j) == len(d[0]) == len(d[1]) and (j["y_true_a"] == j["y_true_b"]).all()
            j = j.rename(columns={"y_true_a": "y_true"})
            cnt[s] = _counts(j, "y_pred_a"), _counts(j, "y_pred_b")
        ids = cnt[SEEDS[0]][0].index
        assert all(c.index.equals(ids) for p in cnt.values() for c in p)
        n = len(ids)
        fa, fb = (np.array([float(_f1([cnt[s][i][k].sum() for k in C])) for s in SEEDS]) for i in (0, 1))
        dd = fa - fb

        def boot(w_of):
            return np.mean([_f1([w_of(s) @ cnt[s][0][k].values for k in C]) - _f1([w_of(s) @ cnt[s][1][k].values for k in C])
                            for s in SEEDS], axis=0)
        w = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=a.B)
        rng = np.random.default_rng(0)
        ws = {s: rng.multinomial(n, np.full(n, 1 / n), size=a.B) for s in SEEDS}
        b, bs = boot(lambda s: w), boot(lambda s: ws[s])
        rest = N_ALL - n
        n_tr = rest - int(rest * 0.15 / 0.85)  # feature_extractor.holdout_split; tablodaki p 286 ile hesaplanmisti
        rows.append(dict(town=town, n_scen=n, lp_mean=fa.mean(), lp_sd=fa.std(ddof=1), nbr_mean=fb.mean(), nbr_sd=fb.std(ddof=1),
                         dF1=dd.mean(), dF1_min=dd.min(), dF1_max=dd.max(), ortak_lo=np.percentile(b, 2.5), ortak_hi=np.percentile(b, 97.5),
                         ortak_oran_le0=(b <= 0).mean(), ayri_lo=np.percentile(bs, 2.5), ayri_hi=np.percentile(bs, 97.5),
                         ayri_oran_le0=(bs <= 0).mean(), n_train=n_tr, p_corr_t=corrected_t(dd, n_tr, n)[1],
                         p_tablo_286=corrected_t(dd, 286, n)[1], B=a.B))
    out = pd.DataFrame(rows)
    out.round(6).to_csv(a.out, index=False)
    print(out.round(4).T.to_string())


if __name__ == "__main__":
    main()
