"""
K7f: CPM akisinin betimleyici istatistikleri (yontem: docs/K7f_yontem.md). Kayitli RSU verisi ve CPMBench akislari ayni kodla olculur.

  python scripts/k7f_cpm_stats.py --format cpmbench --data D/v3_cps_ts/wire --only benign_only --out o.json
  python scripts/k7f_cpm_stats.py --format atcll --data ATCLL/cpm --out rsu.json

`atcll` okuyucusu gercek dosyada dogrulandi (depo 7a3b76f, 16 Ara): kayit `cpm` zarfinin icinde; her saat dosyasi onceki dosyanin son
mesajini birebir yineliyor, yineleme atilir.
"""
import argparse
import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
OUTAGE_MS, REAPPEAR_MS = 5000, 1500
BINS = [(0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 8, "5-8"), (9, 10**9, "9+")]


def read_cpmbench(path):
    """-> {istasyon: [(ms, [(id, sinif)])]}"""
    from annotations import iter_public
    out = defaultdict(list)
    for r in iter_public(path):
        out[r["stationID"]].append((r["timestep"] * 100, [(o["objectID"], o["objectClassification"]) for o in r["perceivedObjects"]]))
    return out


def _v(x):
    return x.get("value") if isinstance(x, dict) else x


def read_atcll(path):
    msgs = []
    with (gzip.open(path, "rt") if path.suffix == ".gz" else open(path)) as f:
        for line in filter(str.strip, f):
            r = json.loads(line)
            r = r.get("cpm", r)
            objs = []
            for c in r["cpmContainers"]:
                if c["containerId"] == 5:
                    for o in c["containerData"]["perceivedObjects"]:
                        k = o.get("classification")
                        k = k[0] if isinstance(k, list) and k else k
                        k = (k or {}).get("objectClass", {})
                        objs.append((o["objectId"], str(_v(k.get("vehicleSubClass") if isinstance(k, dict) else k))))
            msgs.append((int(r["managementContainer"]["referenceTime"]), objs))
    return {"rsu": msgs}


def stream_stats(msgs):
    """Tek istasyonun mesajlari -> toplanabilir sayaclar."""
    msgs = sorted(msgs, key=lambda m: m[0])
    c = {k: Counter() for k in ("n", "size", "cls", "gap", "sec_n", "sec_msg", "sec_obj")}
    last, cur = {}, None

    def close():
        if cur is not None:
            b = next(name for lo, hi, name in BINS if lo <= len(cur[1]) <= hi)
            c["sec_n"][b] += 1
            c["sec_msg"][b] += cur[2]
            c["sec_obj"][b] += cur[3]
    for i, (t, objs) in enumerate(msgs):
        dt = t - msgs[i - 1][0] if i else 100                       # ilk mesaj bir tik sayilir
        if dt > OUTAGE_MS:
            c["n"]["outages"] += 1
            c["n"]["outage_ms"] += dt
        else:
            c["n"]["ms"] += dt
        c["n"]["messages"] += 1
        c["size"][len(objs)] += 1
        sec = t // 1000
        if cur is None or sec != cur[0]:
            close()
            # mesajsiz gecen saniyeler (kesinti disinda) 0 nesneli, 0 mesajli saniyedir
            if cur is not None and dt <= OUTAGE_MS:
                c["sec_n"]["0"] += sec - cur[0] - 1
            cur = [sec, set(), 0, 0]
        cur[2] += 1
        cur[3] += len(objs)
        for oid, k in objs:
            cur[1].add(oid)
            c["cls"][k] += 1
            if oid in last and t > last[oid]:
                g = t - last[oid]
                c["gap"][round(g / 100) if g <= REAPPEAR_MS else "reappear"] += 1
            last[oid] = t
    close()
    return c


def merge(parts):
    tot = defaultdict(Counter)
    for p in parts:
        for k, v in p.items():
            tot[k].update(v)
    return tot


def _median(h):
    n, s = sum(h.values()), 0
    for k in sorted(h):
        s += h[k]
        if 2 * s >= n:
            return k


def summary(t):
    n, size = t["n"], t["size"]
    m, obj = n["messages"], sum(k * v for k, v in size.items())
    gap = {k: v for k, v in t["gap"].items() if k != "reappear"}
    g = sum(gap.values())
    return {
        "messages": m, "station_hours": round(n["ms"] / 3.6e6, 3), "outages": n["outages"], "outage_hours": round(n["outage_ms"] / 3.6e6, 3),
        "cpm_per_s": round(m / (n["ms"] / 1000), 3), "objects_per_cpm": round(obj / m, 3), "objects_per_cpm_median": _median(size),
        "share_0": round(size[0] / m, 4), "share_1": round(size[1] / m, 4), "share_le3": round(sum(v for k, v in size.items() if k <= 3) / m, 4),
        "classes": {k: round(v / obj, 4) for k, v in t["cls"].most_common()} if obj else {},
        "resend_median_s": _median(gap) / 10 if g else None,
        "resend_lt1s": round(sum(v for k, v in gap.items() if k < 10) / g, 4) if g else None,
        "reappear_share": round(t["gap"]["reappear"] / (g + t["gap"]["reappear"]), 4) if g else None,
        "by_density": {b: {"seconds": t["sec_n"][b], "cpm_per_s": round(t["sec_msg"][b] / t["sec_n"][b], 3),
                           "objects_per_s": round(t["sec_obj"][b] / t["sec_n"][b], 3)} for _, _, b in BINS if t["sec_n"][b]},
    }


def _job(a):
    path, fmt = a
    return merge(stream_stats(v) for v in {"cpmbench": read_cpmbench, "atcll": read_atcll}[fmt](path).values())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--format", choices=["cpmbench", "atcll"], required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--only", help="manifest attack_type suzgeci (cpmbench)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    files = sorted(f for f in a.data.glob("*.jsonl.gz" if a.format == "atcll" else "*.jsonl") if not f.name.endswith(".ann.jsonl"))
    if a.only:
        with open(a.data / "manifest.csv") as f:
            keep = {r["scenario_id"] for r in csv.DictReader(f) if r["attack_type"] == a.only}
        files = [f for f in files if f.name[:-6] in keep]
    if not files:
        sys.exit(f"dosya yok: {a.data}")
    if a.format == "atcll":                     # tek istasyon: saat dosyalari birlestirilir (sinirda iz ve saniye bolunmesin)
        msgs = []
        with Pool(a.workers) as pool:
            for d in pool.imap(read_atcll, files):
                new = d["rsu"]
                if msgs and new and new[0] == msgs[-1]:  # saat sinirinda yinelenen mesaj
                    new = new[1:]
                msgs += new
        s = summary(merge([stream_stats(msgs)]))
    else:
        with Pool(a.workers) as pool:
            s = summary(merge(pool.map(_job, [(f, a.format) for f in files])))
    s["files"] = len(files)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(s, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
