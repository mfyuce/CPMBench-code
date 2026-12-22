"""
T4 duzeltmesi (docs/T4_bosluk.md): var olan bir veri surumunde replay iceren senaryolari duzeltilmis enjektorle yeniden uretir, digerlerine
sembolik baglanti koyar. Tip, oran, siddet, aralik, tohum, saldiri tasarimi kaynagin manifest.csv'sinden; kaynak YALNIZ okunur.
Her yeni dosya eskisiyle satir satir karsilastirilir; fark yalniz replay kayitlarinda olabilir:
  - replay etiketli olmayan kayitlar birebir ayni (eski tampon boslugunda kayit yoktu),
  - surekli saldirida eski replay kayitlari da birebir ayni; eklenen tek sey saldirgan basina `lag` kayit, t = 50..50+lag-1,
  - replay saldirgani temiz akistaki her tikte gonderir (bosluk yok).
Kontrol: replay icermeyen bir saldiri senaryosu ayni parametrelerle bayt bayt yeniden uretilir (kod ve tohum dogru mu).

  python scripts/mk_t4fix.py --src D/v3_t3fix --clean D/clean --dst N/v3_t4fix --workers 32
"""
import argparse
import csv
import filecmp
import json
import os
import sys
import tempfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attack_injector import AttackInjector                                   # noqa: E402
from inject_offline import MANIFEST_FIELDS, WARMUP_TICKS, inject_scenario    # noqa: E402

T4, SUF = "replay", (".jsonl", ".ann.jsonl")


def has_t4(r):
    return T4 in r["attack_type"].split("+")


def _inject(clean, out, r):
    duty = tuple(float(x) for x in r["duty"].split(",")) if r.get("duty") else None
    return inject_scenario(clean / f"{r['scenario_id']}.jsonl", out, r["attack_type"], float(r["attacker_ratio"]), int(r["inject_seed"]),
                           severity=float(r.get("severity") or 1), duty=duty, model=r.get("attack_model") or "v3")


def _pairs(d, sid):
    with open(d / f"{sid}.jsonl") as a, open(d / f"{sid}.ann.jsonl") as b:
        pub, ann = a.read().splitlines(), b.read().splitlines()
    assert len(pub) == len(ann), sid
    return [(p, q, json.loads(q)) for p, q in zip(pub, ann)]


def compare(src, new, clean, r):
    """Eski/yeni senaryo farki yalniz replay kayitlarinda mi; eklenen kayit sayisini doner."""
    sid = r["scenario_id"]
    o, n = _pairs(src, sid), _pairs(new, sid)
    other = lambda v: [(p, q) for p, q, a in v if a["label"] != T4]
    assert other(o) == other(n), f"{sid}: replay disi kayit degisti"
    rep = lambda v: {(a["timestep"], a["stationID"]): (p, q) for p, q, a in v if a["label"] == T4}
    ro, rn = rep(o), rep(n)
    assert rn and set(ro) < set(rn), f"{sid}: replay kayitlari eksik"
    extra = Counter(k[1] for k in set(rn) - set(ro))
    if not r.get("duty"):
        lag = max(1, int(round(AttackInjector.REPLAY_LAG_TICKS * float(r.get("severity") or 1))))
        assert all(ro[k] == rn[k] for k in ro), f"{sid}: eski replay kaydi degisti"
        assert all(WARMUP_TICKS <= t < WARMUP_TICKS + lag for t, _ in set(rn) - set(ro)), sid
        assert set(extra) == {s for _, s in rn} and max(extra.values()) <= lag, sid
    att = {s for _, s in rn}
    have = {(a["timestep"], a["stationID"]) for _, _, a in n if a["stationID"] in att}
    with open(clean / f"{sid}.jsonl") as f:
        want = {(c["timestep"], c["stationID"]) for c in map(json.loads, f) if c["stationID"] in att}
    assert have == want, f"{sid}: saldirganda mesaj boslugu"
    return sum(extra.values())


def _job(a):
    src, clean, tmp, r = a
    row = _inject(clean, tmp, r)
    for k in ("attack_type", "attacker_ids", "inject_seed"):
        assert str(row[k]) == str(r[k]), (r["scenario_id"], k)
    return row, compare(src, tmp, clean, r)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, type=Path)
    p.add_argument("--clean", required=True, type=Path, help="kaynagin enjekte edildigi temiz akis (hata katmanlarinda clean_f<l>)")
    p.add_argument("--dst", required=True, type=Path)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args(argv)
    with open(a.src / "manifest.csv") as f:
        old = list(csv.DictReader(f))
    hit = [r for r in old if has_t4(r)]
    ctl = next(r for r in old if r["attack_type"] != "benign_only" and not has_t4(r))
    a.dst.mkdir(parents=True)                                   # var olan surumun ustune yazma
    with tempfile.TemporaryDirectory(dir=a.dst.parent) as tmp:
        tmp = Path(tmp)
        _inject(a.clean, tmp / "ctl", ctl)
        for s in SUF:
            n = ctl["scenario_id"] + s
            if not filecmp.cmp(tmp / "ctl" / n, a.src / n, shallow=False):
                sys.exit(f"HATA kontrol senaryosu farkli: {n}")
        with Pool(a.workers) as pool:
            res = pool.map(_job, [(a.src, a.clean, tmp / "new", r) for r in hit], chunksize=1)
        new = {row["scenario_id"]: row for row, _ in res}
        for r in old:
            for s in SUF:
                n = r["scenario_id"] + s
                if r["scenario_id"] in new:
                    os.replace(tmp / "new" / n, a.dst / n)
                else:
                    (a.dst / n).symlink_to((a.src / n).resolve())
    with open(a.dst / "manifest.csv", "w", newline="") as f:    # en son: manifest varsa surum tamamdir
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, restval="")
        w.writeheader()
        w.writerows(new.get(r["scenario_id"], r) for r in old)
    print(f"{a.dst.name}: {len(hit)}/{len(old)} senaryo yeniden uretildi, {sum(x for _, x in res)} replay kaydi eklendi, "
          f"kontrol {ctl['scenario_id']} ayni")


if __name__ == "__main__":
    main()
