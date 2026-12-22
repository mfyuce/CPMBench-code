"""
R1 graf denetimi (a): EKILMIS SINYAL veri seti — etiket yalniz algi grafi uzerinden gorulebilir.

Temiz (saldirisiz) senaryolardan: her senaryoda bir "isaretci" istasyon M secilir (tohumlu). M'nin tum mesajlarinda
vehicleData.length = 99 m (M'nin kendi dugum ozelliginde belirgin isaret; M benign etiketli). Diger bir istasyon A'nin
anlik goruntu tikindeki (ts % SNAPSHOT_STRIDE == 0) mesaji, o tikte deployable algi kenari M->A varsa (M'nin bir nesnesi A'nin
kendi bildirdigi poza kapidan geciyor; GNN'e giren kenarla ayni kod) "planted" etiketlenir. A'nin kendi mesaji degismez.

Beklenti: algi grafli LP-GNN ~1.0 (kenar kaynagi M'nin isaretini tasir); kenarsiz LP ve tutarlilik ozellikleri cikarilmis
GBM alamaz (A'nin kendi ozelliklerinde bilgi yok; self_corrob/n_exp_peers "beni goren var" bilgisini kismen tasir, bu yuzden
GBM kontrolunde cikarilir). GNN alamazsa hat bozuk.

  python mk_planted.py --clean WORK/e1_v3/clean --out WORK/e1_v3/planted_m
"""

import argparse
import copy
import csv
import random
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

from annotations import read_scenario, write_scenario
from gnn_models import SNAPSHOT_STRIDE
from matching import TimestepView, edges_from_view

MARK_LEN = 99.0
GATE = 4.0


def one(args):
    src, out, seed = args
    recs = read_scenario(src)
    sid = src.stem
    sts = sorted({r["stationID"] for r in recs})
    M = random.Random(f"{seed}-{sid}").choice(sts)
    by = defaultdict(list)
    for r in recs:
        by[r["timestep"]].append(r)
    hit = set()
    for ts, rs in by.items():
        if ts % SNAPSHOT_STRIDE:
            continue
        for a, b in edges_from_view(TimestepView(rs), GATE):
            if a == M:
                hit.add((ts, b))
    new = []
    for r in recs:
        r = copy.deepcopy(r)
        r["label"] = "benign"
        for o in r["perceivedObjects"]:
            o["isMalicious"], o["attackType"] = False, None
        if r["stationID"] == M:
            r["stationDataContainer"]["vehicleData"]["length"] = MARK_LEN
        elif (r["timestep"], r["stationID"]) in hit:
            r["label"] = "planted"
        new.append(r)
    write_scenario(out / f"{sid}.jsonl", new)
    n_pos = sum(r["label"] != "benign" for r in new)
    return {"scenario_id": sid, "attack_type": "planted", "marker": M, "n_stations": len(sts),
            "n_records": len(new), "n_attack_records": n_pos}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clean", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=False)
    files = sorted(f for f in a.clean.glob("*.jsonl") if not f.name.endswith(".ann.jsonl"))
    with Pool(a.workers) as pool:
        rows = pool.map(one, [(f, a.out, a.seed) for f in files], chunksize=1)
    with open(a.out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n = sum(r["n_records"] for r in rows)
    k = sum(r["n_attack_records"] for r in rows)
    print(f"{len(rows)} senaryo, {n} kayit, {k} planted ({k / n:.2%}); isaretci basina ort. "
          f"{k / len(rows):.1f} etiketli mesaj")


if __name__ == "__main__":
    main()
