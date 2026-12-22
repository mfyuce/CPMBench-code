# R1 graf denetimi adim 2: graf_kontrol2 (E10 ayarli, v4) kollari icin kol/saldiri basina F1 ve eslestirilmis farklar.
# python graf_kontrol2_ozet.py --out ../results_r1/graf_kontrol2   (graf_saldiri_f1.table kullanir)
import argparse
from pathlib import Path
import pandas as pd
import graf_saldiri_f1 as G

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, default=G.R / "results_r1/graf_kontrol2")
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
arms = {}
for d in sorted(a.root.glob("e10g_*")):
    for s in G.SEEDS:
        arms.setdefault(d.name, {})[s] = pd.read_csv(d / f"s{s}.test.csv.gz")[G.KEY + ["y_true", "y_pred"]]
P = []
for c in ("", "_nocons"):
    P += [(f"e10g_exp{c}", f"e10g_noedges{c}"), (f"e10g_perc{c}", f"e10g_noedges{c}"), (f"e10g_exp{c}", f"e10g_perc{c}")]
P += [("e10g_exp", "e10g_exp_nocons"), ("e10g_perc", "e10g_perc_nocons"), ("e10g_noedges", "e10g_noedges_nocons")]
G.table(arms, G.R / "e1_v3/v4", {}, "g2", a.out, P)
