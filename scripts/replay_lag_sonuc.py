"""R1 replay ek deneyi ozeti (cpmbench_audit docs/R1_replay_gecikme.md): plaus ile plaus_lag, LightGBM ve LightGBM+komsu, 5 tohum.
Saldiri turune gore F1 eval_unit.per_attack_unit_f1 ile ayni (o turun senaryolarindaki butun birimler), esik o kosunun json'u.
  python scripts/replay_lag_sonuc.py --manifest D/v3_r1/manifest.csv --kosu lgbm=BASE/base:LAG/lag lgbm_nbr=FREN/fren:LAG/lag --out R/ozet.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_unit import per_attack_unit_f1                     # noqa: E402

ATT = ["ghost_vehicle", "position_falsification", "object_pos_falsification", "replay", "sybil", "coordinated_fdi"]
NAME = {"lgbm": "LightGBM", "lgbm_nbr": "LightGBM+komsu"}


def one(d, fam, seed, sat):
    thr = json.load(open(d / f"s{seed}" / f"{fam}.json"))["threshold"]
    p = pd.read_csv(d / f"s{seed}" / f"pred_units_{NAME[fam]}.csv.gz")
    y, yp = p.y_true.values, (p.p_attack.values >= thr).astype(int)
    r = per_attack_unit_f1(y, yp, p.scenario_id.map(sat).values, ATT)
    r["overall"] = round(f1_score(y, yp), 4)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--kosu", nargs="+", required=True, help="aile=plaus_dizin:plaus_lag_dizin")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    m = pd.read_csv(a.manifest)
    sat = dict(zip(m.scenario_id, m.attack_type))
    rows = []
    for k in a.kosu:
        fam, dirs = k.split("=")
        b, l = map(Path, dirs.split(":"))
        for s in range(42, 47):
            for kume, d in (("plaus", b), ("plaus_lag", l)):
                rows.append({"family": fam, "seed": s, "features": kume, **one(d, fam, s, sat)})
    df = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out.with_name(a.out.stem + "_tohum.csv"), index=False)
    cols = ["overall"] + ATT + ["replay_recall", "benign_only_FPR"]
    out = []
    for fam, g in df.groupby("family"):
        b = g[g.features == "plaus"].set_index("seed")[cols]
        l = g[g.features == "plaus_lag"].set_index("seed")[cols]
        for c in cols:
            dd = l[c] - b[c]
            t, p = stats.ttest_rel(l[c], b[c]) if dd.std() > 0 else (np.nan, np.nan)
            out.append({"family": fam, "olcu": c, "plaus": f"{b[c].mean():.3f}+-{b[c].std():.3f}",
                        "plaus_lag": f"{l[c].mean():.3f}+-{l[c].std():.3f}", "fark": round(dd.mean(), 4),
                        "fark_sd": round(dd.std(), 4), "lag_onde": int((dd > 0).sum()), "p": round(p, 4) if p == p else None})
    o = pd.DataFrame(out)
    o.to_csv(a.out, index=False)
    print(o.to_string(index=False))


if __name__ == "__main__":
    main()
