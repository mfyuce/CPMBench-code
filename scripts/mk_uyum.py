"""
R1 deney 3 (docs/R1_fren_uyum.md, on kayitli): uyum saglayan saldirganla v3_r1'in uyarlanmis kopyasi. Ayni temiz akis (temiz_geri.py),
ayni manifest satirlari (tip, oran, saldirganlar, tohum), ayni enjektor; yalniz A1-A3 acik (attack_injector.ADAPTIVE). Butun senaryolar
uretilir (ayni kimlikler: bolmeler ayni), deneyde yalniz test bolmesi okunur.

A2 siniri: durust tutarlilik artiginin %95'ligi. Artik, dedektorun tutarliligiyla ayni: alici-tarafi eslestirme (matching.py, kapi 4 m),
nesne basina eslesen beklenen akranlarla ortalama konum farki (consistency_from_view). Veri: v3_r1'in benign_only senaryolari, butun
tikler, butun durust nesneler. Deger `uyum.json`a yazilir.

Denetimler: T2, T4 ve benign_only senaryolari v3_r1 ile bayt bayt ayni; diger senaryolarda saldirgan olmayan istasyonlarin kayitlari
birebir ayni (yalniz saldirgan kayitlari degisir).

  python scripts/mk_uyum.py p95 --v3 D/v3_r1 --out D/uyum_p95.json --workers 40
  python scripts/mk_uyum.py uret --v3 D/v3_r1 --clean T/clean --p95 D/uyum_p95.json --dst D/v3_uyum --workers 40
  python scripts/mk_uyum.py ilk --v3 D/v3_r1 --out D/uyum_ilk.json --workers 40          # A1' havuzu
  python scripts/mk_uyum.py uret ... --ilk D/uyum_ilk.json --dst D/v3_uyum2              # A1' ile (A1 yerine)
  python scripts/mk_uyum.py sizinti --eski leak_v3.csv --yeni leak_uyum.csv --out R/sizinti_karsi.csv   # durma olcutu

Durma olcutu (on kayitli): uyarlanmis veride leak_audit_v3 AUC > 0,60 olan ve v3_r1'de > 0,60 OLMAYAN (saldiri, alan) varsa deney 3 durur
(cikis kodu 2). Iki denetim ayni --n ile (ayni senaryo ornegi) kosulur.
"""
import argparse
import csv
import filecmp
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from annotations import iter_public                         # noqa: E402
from inject_offline import MANIFEST_FIELDS, inject_scenario  # noqa: E402

ADAPT = ("A1", "A2", "A3")
UNCHANGED = {"benign_only", "position_falsification", "replay"}


def _residuals(a):
    """Bir senaryonun durust nesne artiklari (consistency_from_view ile ayni tanim, nesne basina)."""
    v3, sid = a
    from matching import TimestepView, match_pairs, EXPECT_RANGE_M
    gate = 4.0
    by = {}
    for r in iter_public(v3 / f"{sid}.jsonl"):
        by.setdefault(r["timestep"], []).append(r)
    out = []
    for ts in sorted(by):
        view = TimestepView(by[ts])
        pairs = match_pairs(view, gate)
        matched = {}
        for (A, B), ms in pairs.items():
            for i, j, dp in ms:
                matched.setdefault((A, i), {})[B] = dp
                matched.setdefault((B, j), {})[A] = dp
        pos = {st: view.self_pv[st][:2] for st in view.stations}
        for st in view.stations:
            for i, o in enumerate(view.objs[st]):
                exp = [p for p in view.stations if p != st and gate < np.hypot(*(pos[p] - o[:2])) <= EXPECT_RANGE_M]
                hit = [matched[(st, i)][p] for p in exp if p in matched.get((st, i), {})]
                if hit:
                    out.append(float(np.mean(hit)))
    return out


def p95(a):
    man = list(csv.DictReader(open(a.v3 / "manifest.csv")))
    sids = [r["scenario_id"] for r in man if r["attack_type"] == "benign_only"]
    with Pool(a.workers) as pool:
        res = [x for xs in pool.map(_residuals, [(a.v3, s) for s in sids], chunksize=1) for x in xs]
    v = np.array(res)
    o = {"a2_bound_m": float(np.quantile(v, 0.95)), "n_objects": int(len(v)), "n_scenarios": len(sids),
         "median_m": float(np.median(v)), "q99_m": float(np.quantile(v, 0.99)),
         "tanim": "benign_only senaryolar, durust nesne artigi (matching.consistency_from_view, kapi 4 m), %95'lik"}
    a.out.write_text(json.dumps(o, indent=1))
    print(o)


def _first_seen(a):
    """A1' havuzu: istasyonun ilk mesajinda OLMAYAN her durust nesnenin (istasyon, objectID) ilk gorundugu uzaklik (m, yayimlanan x, y)."""
    v3, sid = a
    seen, first, out = {}, {}, []
    for r in iter_public(v3 / f"{sid}.jsonl"):
        st = r["stationID"]
        first.setdefault(st, r["timestep"])
        s = seen.setdefault(st, set())
        for o in r["perceivedObjects"]:
            if o["objectID"] not in s:
                s.add(o["objectID"])
                if r["timestep"] != first[st]:
                    out.append(round(float(np.hypot(o["xDistance"], o["yDistance"])), 2))
    return out


def ilk(a):
    man = list(csv.DictReader(open(a.v3 / "manifest.csv")))
    sids = [r["scenario_id"] for r in man if r["attack_type"] == "benign_only"]
    with Pool(a.workers) as pool:
        v = sorted(x for xs in pool.map(_first_seen, [(a.v3, s) for s in sids], chunksize=1) for x in xs)
    q = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])
    o = {"tanim": "benign_only senaryolar, istasyonun ilk mesajinda olmayan durust nesnenin ilk gorunme uzakligi (m)",
         "n": len(v), "n_scenarios": len(sids), "q05_q25_q50_q75_q95": [round(float(x), 2) for x in q], "pool_m": v}
    a.out.write_text(json.dumps(o))
    print({k: o[k] for k in o if k != "pool_m"})


def _pairs(d, sid):
    with open(d / f"{sid}.jsonl") as f, open(d / f"{sid}.ann.jsonl") as g:
        return list(zip(f.read().splitlines(), g.read().splitlines()))


def _job(a):
    v3, clean, dst, row, bound, pool = a
    sid = row["scenario_id"]
    duty = tuple(float(x) for x in row["duty"].split(",")) if row.get("duty") else None
    got = inject_scenario(clean / f"{sid}.jsonl", dst, row["attack_type"], float(row["attacker_ratio"]), int(row["inject_seed"]),
                          severity=float(row.get("severity") or 1), duty=duty, model=row.get("attack_model") or "v3",
                          adaptive=ADAPT, a2_bound=bound, a1_pool=pool)
    for k in ("attack_type", "attacker_ids", "inject_seed", "n_stations", "n_attackers"):
        assert str(got[k]) == str(row[k]), (sid, k)
    if row["attack_type"] in UNCHANGED:
        same = all(filecmp.cmp(dst / (sid + s), v3 / (sid + s), shallow=False) for s in (".jsonl", ".ann.jsonl"))
        assert same, f"{sid}: degismemesi gereken senaryo degisti"
    else:
        att = set(map(int, str(row["attacker_ids"]).split()))
        key = lambda pq: (json.loads(pq[1])["timestep"], json.loads(pq[1])["stationID"], json.loads(pq[1])["trueStationID"])
        old = {key(x): x for x in _pairs(v3, sid) if json.loads(x[1])["trueStationID"] not in att}
        new = {key(x): x for x in _pairs(dst, sid) if json.loads(x[1])["trueStationID"] not in att}
        assert old == new, f"{sid}: saldirgan disi kayit degisti"
    return got


def uret(a):
    bound = json.loads(a.p95.read_text())["a2_bound_m"]
    a1p = json.loads(a.ilk.read_text())["pool_m"] if a.ilk else None
    rows = list(csv.DictReader(open(a.v3 / "manifest.csv")))
    a.dst.mkdir(parents=True)                                   # var olan surumun ustune yazma
    with Pool(a.workers) as pool:
        got = pool.map(_job, [(a.v3, a.clean, a.dst, r, bound, a1p) for r in rows], chunksize=1)
    (a.dst / "uyum.json").write_text(json.dumps({"adaptive": ADAPT, "a2_bound_m": bound, "a1": "A1'" if a1p else "A1",
                                                 "a1_pool": str(a.ilk) if a1p else None, "kaynak": str(a.v3),
                                                 "temiz": str(a.clean)}, indent=1))
    with open(a.dst / "manifest.csv", "w", newline="") as f:   # en son: manifest varsa surum tamamdir
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(sorted(got, key=lambda r: r["scenario_id"]))
    print(f"{len(got)} senaryo -> {a.dst}; A2 siniri {bound:.3f} m; T2/T4/benign bayt bayt ayni, saldirgan disi kayitlar ayni")


GATE = 0.60


def sizinti(a):
    import pandas as pd
    o, n = pd.read_csv(a.eski), pd.read_csv(a.yeni)
    m = n.merge(o, on=["attack", "field"], how="left", suffixes=("_uyum", "_r1")).fillna({"auc_r1": 0.5})
    m["yeni_alan"] = (m["auc_uyum"] > GATE) & (m["auc_r1"] <= GATE)
    m.sort_values(["yeni_alan", "auc_uyum"], ascending=False).to_csv(a.out, index=False)
    bad = m[m["yeni_alan"]]
    print(f"AUC > {GATE} yeni alan: {len(bad)}")
    if len(bad):
        print(bad.to_string(index=False))
    print("SONUC: " + ("DUR (deney 3)" if len(bad) else "GECER"))
    sys.exit(2 if len(bad) else 0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("p95")
    q.add_argument("--v3", type=Path, required=True); q.add_argument("--out", type=Path, required=True)
    q.add_argument("--workers", type=int, default=8)
    u = sub.add_parser("uret")
    u.add_argument("--v3", type=Path, required=True); u.add_argument("--clean", type=Path, required=True)
    u.add_argument("--p95", type=Path, required=True); u.add_argument("--dst", type=Path, required=True)
    u.add_argument("--workers", type=int, default=8)
    u.add_argument("--ilk", type=Path, default=None, help="A1' havuzu (mk_uyum.py ilk); yoksa A1")
    i = sub.add_parser("ilk")
    i.add_argument("--v3", type=Path, required=True); i.add_argument("--out", type=Path, required=True)
    i.add_argument("--workers", type=int, default=8)
    z = sub.add_parser("sizinti")
    z.add_argument("--eski", type=Path, required=True); z.add_argument("--yeni", type=Path, required=True)
    z.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    {"p95": p95, "uret": uret, "sizinti": sizinti, "ilk": ilk}[a.cmd](a)


if __name__ == "__main__":
    main()
