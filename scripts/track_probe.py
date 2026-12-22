"""
Iz yoklamasi (nesne gecmisi): ayni gonderenin ayni objectID'si ardisik tiklerde gonderen cercevesinde tam v*dt ilerliyor mu?
Durust nesnede konum gurultusu (sigma = 0.1 + 0.02 d) ve gonderenin kendi hareketi bunu engeller; gurultusuz uretilen sahte iz ele verilir.
leak_audit_v3 tek mesaja, timing_probe yalniz zamana bakar; ikisi de bunu goremez (T1, 16 Ara 2026). Ogrenme yok, tek sabit kural:
nesne, RUN ardisik tikte her eksende <= TOL m sapiyorsa isaretlenir; isaretli nesne tasiyan mesaj ve 1 s penceresi isaretlenir.

  python scripts/track_probe.py --data D/v3_t4fix --workers 8 --out track.csv [--max-f1 0.2]
"""
import argparse
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                             # noqa: E402
import pandas as pd                                            # noqa: E402
from annotations import ann_path, iter_public, scenario_files  # noqa: E402

TOL, RUN, TICK_S, WIN = 0.02, 3, 0.1, 10


def scenario(f):
    """-> (saldiri tipi, sayaclar, [saldirili / saldirisiz mesajlarda nesne artiklari])"""
    last, run, units, c, res = {}, {}, {}, Counter(), ([], [])
    kind = "benign_only"
    rows = sorted(((r, a["label"]) for r, a in zip(iter_public(f), iter_public(ann_path(f)))), key=lambda x: x[0]["timestep"])
    for r, lab in rows:
        ts, st, atk, flag = r["timestep"], r["stationID"], lab != "benign", False
        kind = lab if atk else kind
        for o in r["perceivedObjects"]:
            k, cur = (st, o["objectID"]), (ts, o["xDistance"], o["yDistance"], o["xSpeed"], o["ySpeed"])
            p = last.get(k)
            last[k] = cur
            if p is None or ts - p[0] != 1:
                run[k] = 0
                continue
            d = max(abs(cur[1] - p[1] - p[3] * TICK_S), abs(cur[2] - p[2] - p[4] * TICK_S))
            run[k] = run[k] + 1 if d <= TOL else 0
            flag |= run[k] >= RUN
            res[atk].append(d)
        c["msg", atk, flag] += 1
        u = units.setdefault((st, ts // WIN), [False, False])
        u[0] |= atk
        u[1] |= flag
    for a, b in units.values():
        c["unit", a, b] += 1
    return kind, c, [np.array(x[:: max(1, len(x) // 2000)]) for x in res]


def prf(c, k):
    tp, fp, fn = c[k, True, True], c[k, False, True], c[k, True, False]
    return {f"{k}_precision": tp / (tp + fp) if tp + fp else 0.0, f"{k}_recall": tp / (tp + fn) if tp + fn else 0.0,
            f"{k}_f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-f1", type=float, help="kapi: herhangi bir saldirida birim F1 bunu asarsa cikis kodu 1")
    a = p.parse_args(argv)
    tot, res, n = {}, {}, Counter()
    with Pool(a.workers) as pool:
        for kind, c, x in pool.imap_unordered(scenario, scenario_files(a.data)):
            tot.setdefault(kind, Counter()).update(c)
            res.setdefault(kind, []).append(x)
            n[kind] += 1
    rows = []
    for k in sorted(tot):
        q = [np.concatenate([x[i] for x in res[k]]) for i in (0, 1)]
        rows.append({"attack": k, "scenarios": n[k], **prf(tot[k], "unit"), **prf(tot[k], "msg"),
                     "resid_median_benign_msgs": float(np.median(q[0])) if len(q[0]) else np.nan,
                     "resid_median_attack_msgs": float(np.median(q[1])) if len(q[1]) else np.nan})
    d = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out, index=False)
    print(d.round(4).to_string(index=False))
    if a.max_f1 is not None and (d["unit_f1"] > a.max_f1).any():
        sys.exit("IZ: " + ", ".join(d.loc[d["unit_f1"] > a.max_f1, "attack"]))


if __name__ == "__main__":
    main()
