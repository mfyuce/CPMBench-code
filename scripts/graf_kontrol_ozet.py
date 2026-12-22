# R1 graf denetimi (a)(b)(d): ad basina test F1 ort+-std, eslesmis dF1 ve duzeltilmis t.
# python graf_kontrol_ozet.py [kok]
import sys, json, itertools
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from e9_sig import corrected_t
root = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "cpmbench_r1/results_r1/graf_kontrol")
F1 = {}
for d in sorted(p for p in root.iterdir() if p.is_dir() and p.name not in ("log", "claim")):
    for f in sorted(d.glob("s*.json")):
        j = json.loads(f.read_text())
        F1.setdefault(d.name, {})[j["seed"]] = j["test_F1"]
print("| ad | n | test F1 ort ± std |\n|---|---|---|")
for n, v in F1.items():
    a = np.array(list(v.values()))
    print(f"| {n} | {len(a)} | {a.mean():.3f} ± {a.std(ddof=1) if len(a)>1 else 0:.3f} |")
PAIRS = [(a, b) for pre, names in (("planted", ["lp_perc", "lp_noedges", "lp_prox", "lp_perc_shuf", "lgbm", "lgbm_nbr", "lgbm_nocons"]),
                                   ("main", ["lp_perc", "lp_perc_shuf", "lp_prox", "lp_prox_shuf", "lp_noedges", "lgbm", "lgbm_nbr", "lgbm_nocons", "lgbm_nbr_nocons", "lp_perc_nocons", "lp_prox_nocons", "lp_noedges_nocons"]))
         for a, b in itertools.combinations([f"{pre}_{x}" for x in names], 2)]
print("\n| A | B | ΔF1 (A−B) | düz. t | p |\n|---|---|---|---|---|")
for a, b in PAIRS:
    if a in F1 and b in F1:
        s = sorted(set(F1[a]) & set(F1[b]))
        if len(s) < 3: continue
        d = np.array([F1[a][k] - F1[b][k] for k in s])
        t, p = corrected_t(d, 352, 77)
        print(f"| {a} | {b} | {d.mean():+.3f} | {t:.2f} | {p:.3g} |")
