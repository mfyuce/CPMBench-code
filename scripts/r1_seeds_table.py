"""
7 Ara: `r1_seeds_t3fix.sh` ciktilarinin ozeti (varsayilan yapilandirma, duzeltilmis T3 verisi, tohum 42-46).

  - ana tablo: main_plaus_s<tohum>/table3.csv (tum modeller); ortalama +- std
  - E5: lp_<varyant>_s<tohum> (LP-GNN ablasyonu) ve evolvegcn_hi; ΔF1 = LP tam - varyant ve LightGBM'e gore, tohum basina,
    duzeltilmis yeniden ornekleme t-testi (Nadeau-Bengio, e9_sig ile ayni 352/77)
  - oracle / base: oracle_plaus_s*, base_deploy_s* modelleri, ana kosuya gore ΔF1
  - E8: e8tab_<ayar>_s* (tablosal) ve e8lp_<ayar>_s* (LP-GNN); ΔF1 = LP - LightGBM, tohum 42-44

  python scripts/r1_seeds_table.py --root WORK/results_r1/t3fix_seeds --out results_r1/r1_seeds
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from e9_sig import corrected_t

SEEDS = [42, 43, 44, 45, 46]
LP = "Local-Preserving-GNN"
VARIANTS = ["full", "gru_only", "gat_only", "mean", "no_edge_attr", "no_edges"]


def t3(d, pat="table3.csv"):
    """Bir kosunun model -> satir tablosu (yoksa None)."""
    for f in ([d / pat] if "*" not in pat else sorted(d.glob(pat))):
        if f.exists():
            return pd.read_csv(f).set_index("Model")
    return None


def collect(root, prefix, pat="table3.csv", seeds=SEEDS):
    out = {}
    for s in seeds:
        t = t3(root / f"{prefix}_s{s}", pat)
        if t is not None:
            out[s] = t
    return out


def msd(vals):
    v = np.array(list(vals), dtype=float)
    return f"{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else float('nan'):.3f} (n={len(v)})"


def dstat(a, b):
    """a, b: {tohum: F1}; ortak tohumlarda ΔF1 = a - b ve duzeltilmis t-testi."""
    ks = sorted(set(a) & set(b))
    if len(ks) < 3:
        return {"n": len(ks)}
    d = np.array([a[k] - b[k] for k in ks])
    t, p = corrected_t(d, 352, 77)
    return {"n": len(ks), "dF1": d.mean(), "min": d.min(), "max": d.max(), "ustte": int((d > 0).sum()), "p": p}


def f1s(runs, model, col="F1"):
    return {s: t.loc[model, col] for s, t in runs.items() if model in t.index}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []

    # --- ana tablo ---
    main_runs = collect(a.root, "main_plaus")
    if main_runs:
        models = sorted({m for t in main_runs.values() for m in t.index})
        for m in models:
            rows.append({"bolum": "ana", "ad": m, **{"F1": msd(f1s(main_runs, m).values())}})

    # --- E5 ---
    lp_runs = {v: collect(a.root, f"lp_{v}", "table3_local_preserving*.csv") for v in VARIANTS}
    lp_runs["evolvegcn_hi"] = collect(a.root, "evolvegcn_hi", "table3_evolvegcn_hi.csv")
    full = f1s(lp_runs["full"], next(iter(next(iter(lp_runs["full"].values())).index))) if lp_runs["full"] else {}
    lgbm = f1s(main_runs, "LightGBM")
    for v, runs in lp_runs.items():
        if not runs:
            continue
        mdl = next(iter(next(iter(runs.values())).index))
        f = f1s(runs, mdl)
        r = {"bolum": "E5", "ad": v, "F1": msd(f.values())}
        for nm, ref in (("LPtam-varyant", None), ("LP-LightGBM", None)):
            pass
        st = dstat(full, f) if v not in ("full",) else {}
        r.update({f"dLPtam_{k}": x for k, x in st.items()})
        st = dstat(f, lgbm)
        r.update({f"dLGBM_{k}": x for k, x in st.items()})
        rows.append(r)

    # --- oracle, base ---
    for tag, prefix in (("oracle", "oracle_plaus"), ("base", "base_deploy")):
        runs = collect(a.root, prefix)
        for m in sorted({m for t in runs.values() for m in t.index}):
            f = f1s(runs, m)
            r = {"bolum": tag, "ad": m, "F1": msd(f.values())}
            st = dstat(f, f1s(main_runs, m))
            r.update({f"d_ana_{k}": x for k, x in st.items()})
            rows.append(r)

    # --- E8 ---
    names = sorted({d.name[len("e8lp_"):-len("_s42")] for d in a.root.glob("e8lp_*_s42")}
                   | {d.name[len("e8tab_"):-len("_s42")] for d in a.root.glob("e8tab_*_s42")})
    for n in names:
        lpr = collect(a.root, f"e8lp_{n}", "table3_local_preserving*.csv", [42, 43, 44])
        tab = collect(a.root, f"e8tab_{n}", seeds=[42, 43, 44])
        r = {"bolum": "E8", "ad": n}
        fl, fg = ({s_: t.iloc[0]["F1"] for s_, t in lpr.items()}), f1s(tab, "LightGBM")
        if fl:
            r["LP"] = msd(fl.values())
        if fg:
            r["LightGBM"] = msd(fg.values())
        if fl and fg:
            ks = sorted(set(fl) & set(fg))
            r["dLP-LGBM"] = np.mean([fl[k] - fg[k] for k in ks])
            r["n"] = len(ks)
        rows.append(r)

    out = pd.DataFrame(rows)
    out.to_csv(a.out / "r1_seeds_ozet.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.max_columns", 30, "display.max_colwidth", 40):
        for b, g in out.groupby("bolum", sort=False):
            print(f"\n== {b}")
            print(g.drop(columns="bolum").dropna(axis=1, how="all").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
