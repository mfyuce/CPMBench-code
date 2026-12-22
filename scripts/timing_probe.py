"""
Zamanlama izi yoklamasi: birimler YALNIZ mesaj zamanlamasiyla (msg_dt: pencere ortalamasi, gecikmeli farklar, birikimli ortalama; make_units)
siniflanirsa her saldiri ne kadar ele verilir? leak_audit_v3 tek mesaj alanlarina bakar, istasyonun zaman icindeki susmasini/gec baslamasini
gormez (T4 tampon boslugu boyle kacti, 16 Ara 2026). Saldiri basina ayri model; senaryo duzeyinde 70/30, 5 bolme. AUC ~0.5 beklenir.
Yuksek deger tek basina hata demek degildir (or. Sybil kimligi gercekten sonradan belirir); her biri aciklanmali.

  python scripts/timing_probe.py --data D/v3_t3fix --workers 32 --out timing.csv
"""
import argparse
import random
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                             # noqa: E402
import pandas as pd                                            # noqa: E402
from annotations import ann_path, iter_public, scenario_files  # noqa: E402
from eval_unit import make_units                               # noqa: E402
from plausibility import _gdt_dt                               # noqa: E402


def timing_rows(f):
    sid = f.name[: -len(".jsonl")]
    by = defaultdict(list)
    for r, a in zip(iter_public(f), iter_public(ann_path(f))):
        assert (r["timestep"], r["stationID"]) == (a["timestep"], a["stationID"])
        by[r["stationID"]].append((r["timestep"], r["generationDeltaTime"], a["label"]))
    rows = []
    for st, v in by.items():
        v.sort(key=lambda x: x[0])
        prev = None
        for ts, g, lab in v:
            rows.append((sid, st, ts, lab, int(lab != "benign"), 0.0 if prev is None else _gdt_dt(prev, g)))
            prev = g
    return pd.DataFrame(rows, columns=["scenario_id", "station_id", "timestep", "label_str", "label_bin", "msg_dt"])


def pencere_auc(te, p):
    """Ayni pencere icindeki AUC'lerin (pozitif x negatif) cift sayisiyla agirlikli ortalamasi: gecen sure sabitken ayrilabilirlik."""
    from sklearn.metrics import roc_auc_score
    a = b = 0
    for i in te.reset_index(drop=True).groupby("window").groups.values():
        y = te["label_bin"].values[i]
        n = int(y.sum() * (len(y) - y.sum()))
        if n:
            a, b = a + n * roc_auc_score(y, p[i]), b + n
    return a / b if b else float("nan")


def probe(df, splits=5):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import f1_score, roc_auc_score
    u, cols = make_units(df, ["msg_dt"])
    sc, res = sorted(u["scenario_id"].unique()), []
    for s in range(splits):
        o = sc[:]
        random.Random(s).shuffle(o)
        n = int(0.7 * len(o))
        tr, te = u[u["scenario_id"].isin(o[:n])], u[u["scenario_id"].isin(o[n:])]
        p = HistGradientBoostingClassifier(max_iter=150, random_state=s).fit(tr[cols].values, tr["label_bin"]).predict_proba(te[cols].values)[:, 1]
        res.append((roc_auc_score(te["label_bin"], p), f1_score(te["label_bin"], p > 0.5), pencere_auc(te, p)))
    return len(sc), *np.mean(res, axis=0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-auc", type=float, help="kapi: herhangi bir saldirida AUC bunu asarsa cikis kodu 1")
    p.add_argument("--max-auc-pencere", type=float, help="kapi (rastgele baslangic): ayni pencere icindeki AUC; Sybil disi")
    a = p.parse_args(argv)
    with Pool(a.workers) as pool:
        parts = pool.map(timing_rows, scenario_files(a.data), chunksize=1)
    man = pd.read_csv(a.data / "manifest.csv") if (a.data / "manifest.csv").exists() else None
    by = defaultdict(list)
    att = dict(zip(man["scenario_id"], man["attack_type"])) if man is not None else {}
    for d in parts:
        if len(d) and d["label_bin"].any():
            by[att.get(d["scenario_id"].iat[0]) or d.loc[d["label_bin"] == 1, "label_str"].mode()[0]].append(d)
    rows = [(k, *probe(pd.concat(v, ignore_index=True))) for k, v in sorted(by.items())]
    t = pd.DataFrame(rows, columns=["attack_type", "n_scenarios", "AUC", "F1", "AUC_pencere"]).round(4)
    t.to_csv(a.out, index=False)
    print(t.to_string(index=False))
    if a.max_auc is not None and not (len(t) and (t["AUC"] <= a.max_auc).all()):
        sys.exit(f"HATA zamanlama izi: AUC > {a.max_auc}")
    x = t.loc[t["attack_type"] != "sybil", "AUC_pencere"]
    if a.max_auc_pencere is not None and not (len(x) and (x <= a.max_auc_pencere).all()):
        sys.exit(f"HATA zamanlama izi: ayni pencerede AUC > {a.max_auc_pencere}")


if __name__ == "__main__":
    main()
