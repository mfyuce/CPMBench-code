"""
R1 (Hakem 2, madde 5): CPM'e ozgu kural tabanli taban (VeReMi/F2MD tipi esik kontrolleri), egitimsiz.
Bir birim (senaryo, istasyon, 1 s pencere) pozitiftir, herhangi bir kural tetiklenirse (OR). Kurallar pencere-ortalamali plausibility ve
tutarlilik ozelliklerinde tek yonlu esiklerdir (kinematik sicrama, hiz/yon/ivme artigi, mesaj aralari, akran dogrulamasi, tutarlilik).
Esikler yalniz val'de, koordinat cikisiyla F1'i enbuyuklemek icin secilir (kural kapatilabilir). Test: genel ve saldiri basina F1.

  python rule_baseline.py --dataset WORK/e1_v3/v3_t3fix --out ../results_r1/rule_baseline
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import e9_tune as T

RULES = [  # (ozellik, yon)  yon +1: deger > esik tetikler; -1: deger < esik tetikler
    ("pos_jump", +1), ("speed_resid", +1), ("heading_resid", +1), ("acc_resid", +1), ("msg_dt", +1),
    ("self_corrob", -1), ("self_resid", +1), ("mean_agreement", -1), ("min_agreement", -1), ("pos_variance", +1),
]


def fire(u, thr):
    f = np.zeros(len(u), dtype=bool)
    for (c, d), t in zip(RULES, thr):
        if t is None:
            continue
        f |= (u[c].values > t) if d > 0 else (u[c].values < t)
    return f


def fit(val):
    y = val["label_bin"].values
    grids = []
    for c, d in RULES:
        q = np.unique(np.quantile(val[c].values, np.linspace(0.02, 0.98, 49)))
        grids.append(q)
    thr = [None] * len(RULES)
    best = f1_score(y, fire(val, thr), zero_division=0)
    for _ in range(3):
        for i in range(len(RULES)):
            cand = [None] + list(grids[i])
            sc = []
            for t in cand:
                th = list(thr); th[i] = t
                sc.append(f1_score(y, fire(val, th), zero_division=0))
            j = int(np.argmax(sc))
            if sc[j] > best + 1e-9:
                best, thr[i] = sc[j], cand[j]
    return thr, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--cache-dir")
    a = ap.parse_args()
    T._setup(8)
    from eval_unit import make_units, per_attack_unit_f1, scenario_attack_types
    from feature_extractor import FEATURE_COLS
    cache = Path(a.cache_dir) if a.cache_dir else Path.home() / ".cache" / "cpmbench"
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in a.seeds:
        tr, va, te = T.load_split(a.dataset, s, cache)
        vu, _ = make_units(va, FEATURE_COLS)
        tu, _ = make_units(te, FEATURE_COLS)
        thr, vf = fit(vu)
        pred = fire(tu, thr).astype(int)
        y = tu["label_bin"].values
        r = {"seed": s, "val_F1": round(vf, 4), "test_F1": round(f1_score(y, pred, zero_division=0), 4),
             "thresholds": {c: (None if t is None else float(t)) for (c, _), t in zip(RULES, thr)}}
        r.update(per_attack_unit_f1(y, pred, tu["scenario_attack"].values,
                                    ["ghost_vehicle", "position_falsification", "object_pos_falsification", "replay", "sybil", "coordinated_fdi"]))
        rows.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "thresholds"}), flush=True)
    pd.DataFrame(rows).drop(columns=["thresholds"]).to_csv(a.out / "rule_baseline_tohum.csv", index=False)
    (a.out / "rule_baseline_esikler.json").write_text(json.dumps(rows, indent=1))
    d = pd.DataFrame(rows).drop(columns=["thresholds", "seed"])
    s = pd.DataFrame({"mean": d.mean(), "std": d.std(ddof=1)}).round(4)
    s.to_csv(a.out / "rule_baseline_ozet.csv")
    print(s.to_string())


if __name__ == "__main__":
    main()
