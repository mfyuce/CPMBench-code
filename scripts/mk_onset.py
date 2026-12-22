"""
Rastgele saldiri baslangici: kaynagin butun senaryolari ayni temiz akis, saldirgan, oran, siddet ve enjeksiyon tohumuyla
yeniden uretilir; tek fark baslangic tiki. Tik senaryo basina U{50..600} (5-60 s), ayri sabit tohumla, butun saldirganlara ortak; saldiri
senaryo sonuna (90 s) kadar surer. Tik manifest.csv'nin "onset" sutununda (saldirisiz senaryoda bos). Kaynak YALNIZ okunur.
Denetim: (1) onset=50 kaynagi bayt bayt uretir (butun senaryolar), (2) saldirgan olmayanlarin kayitlari kaynakla ayni, (3) baslangictan once
saldiri etiketi ve yeni istasyon yok, (4) replay ve Sybil tam baslangic tikinde baslar.

  python scripts/mk_onset.py --src N/v3_r1 --clean E1/clean --dst M/v3_onset --workers 32
  ... --yuvarla 10   ayni cekilis, yukari dogru 10'un katina      --sabit 55   butun senaryolar 55. tik
"""
import argparse
import csv
import filecmp
import json
import random
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inject_offline import MANIFEST_FIELDS, WARMUP_TICKS, inject_scenario    # noqa: E402

ONSET_SEED = 20261222
ONSET_MAX = 600
SUF = (".jsonl", ".ann.jsonl")


def onsets(sids, seed=ONSET_SEED, yuvarla=1):
    r = random.Random(seed)
    return {s: -(-r.randint(WARMUP_TICKS, ONSET_MAX) // yuvarla) * yuvarla for s in sorted(sids)}


def _inject(clean, out, r, onset):
    assert not r["duty"], r["scenario_id"]
    row = inject_scenario(clean / f"{r['scenario_id']}.jsonl", out, r["attack_type"], float(r["attacker_ratio"]), int(r["inject_seed"]),
                          severity=float(r["severity"]), model=r["attack_model"], onset=onset)
    for k in ("attack_type", "attacker_ids", "inject_seed"):
        assert str(row[k]) == str(r[k]), (r["scenario_id"], k)
    return row


def _oku(d, sid):
    with open(d / f"{sid}.jsonl") as a, open(d / f"{sid}.ann.jsonl") as b:
        return [(x, y, json.loads(y)) for x, y in zip(a, b, strict=True)]


def denetle(src, dst, row, onset):
    sid, att = row["scenario_id"], set(map(int, row["attacker_ids"].split()))
    o, n = _oku(src, sid), _oku(dst, sid)
    ist = {a["stationID"] for _, _, a in o if a["timestep"] < WARMUP_TICKS}     # gercek istasyonlar
    dur = lambda v: [(x, y) for x, y, a in v if a["stationID"] in ist - att]
    assert dur(o) == dur(n), f"{sid}: durust kayit degisti"
    ilk = min((a["timestep"] for _, _, a in n if a["label"] != "benign"), default=None)
    yeni = min((a["timestep"] for _, _, a in n if a["stationID"] not in ist), default=None)
    assert ilk is None or ilk >= onset, f"{sid}: baslangictan once saldiri"
    assert yeni is None or yeni >= onset, f"{sid}: baslangictan once takma ad"
    if row["attack_type"] in ("replay", "sybil"):
        assert ilk == onset, f"{sid}: saldiri {ilk}, baslangic {onset}"
    if row["attack_type"] == "sybil":
        assert yeni == onset, f"{sid}: takma ad {yeni}, baslangic {onset}"


def _job(a):
    src, clean, dst, tmp, r, onset = a
    sid = r["scenario_id"]
    _inject(clean, tmp, r, WARMUP_TICKS)
    for s in SUF:
        assert filecmp.cmp(tmp / (sid + s), src / (sid + s), shallow=False), f"{sid}{s}: onset=50 kaynagi uretmedi"
        (tmp / (sid + s)).unlink()
    row = _inject(clean, dst, r, onset)
    denetle(src, dst, row, onset)
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, type=Path)
    p.add_argument("--clean", required=True, type=Path)
    p.add_argument("--dst", required=True, type=Path)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--yuvarla", type=int, default=1, help="baslangic tiki yukari dogru bunun katina")
    p.add_argument("--sabit", type=int, help="cekilis yerine butun senaryolarda bu tik")
    a = p.parse_args(argv)
    with open(a.src / "manifest.csv") as f:
        old = list(csv.DictReader(f))
    sids = [r["scenario_id"] for r in old]
    on = dict.fromkeys(sids, a.sabit) if a.sabit else onsets(sids, yuvarla=a.yuvarla)
    a.dst.mkdir(parents=True)                                   # var olan surumun ustune yazma
    with tempfile.TemporaryDirectory(dir=a.dst.parent) as tmp, Pool(a.workers) as pool:
        rows = pool.map(_job, [(a.src, a.clean, a.dst, Path(tmp), r, on[r["scenario_id"]]) for r in old], chunksize=1)
    with open(a.dst / "manifest.csv", "w", newline="") as f:    # en son: manifest varsa surum tamamdir
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS + ["onset"])
        w.writeheader()
        w.writerows(rows)
    print(f"{a.dst.name}: {len(rows)} senaryo; onset=50 kaynakla bayt bayt ayni; "
          f"saldiri kaydi {sum(int(r['n_attack_records']) for r in old)} -> {sum(r['n_attack_records'] for r in rows)}")


if __name__ == "__main__":
    main()
