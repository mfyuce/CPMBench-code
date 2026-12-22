"""
Var olan bir veri surumunun BUTUN senaryolarini guncel enjektorle yeniden uretir (docs/T1_iz.md). Tip, oran, siddet, aralik, tohum ve saldiri
tasarimi kaynagin manifest.csv'sinden; kaynak YALNIZ okunur. Temiz akistaki "unknown" sinifi inject_offline'da duzeltilir.
Denetim (kaynak T4 boslugu duzeltilmis surum olmali): T1 ve T6 etiketli olmayan her kayit, nesne sinifi disinda kaynakla birebir ayni olmali;
T1/T6 kayitlarinda da durust nesneler birebir ayni kalmali. Uydurma nesne KIMLIKLE degil liste sirasiyla ayiklanir (ann.objects ayni sirada):
eski v3_f2_t4fix s00357'de uydurma iz, sonradan gorunen durust nesneyle ayni kimligi tasiyor. Yeni veride ayni mesajda kimlik cakismasi hatadir.

  --kimlik DIZIN...: yalniz okur; uydurma kimligin ayni gonderende durust nesnede de gorulup gorulmedigini sayar (mesaj ici ve senaryo boyu).

  python scripts/mk_yeniden.py --src E/v3_t4fix --clean D/clean --dst N/v3_r1 --workers 32
"""
import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inject_offline import MANIFEST_FIELDS    # noqa: E402
from mk_t4fix import _inject                  # noqa: E402

NEW = {"ghost_vehicle", "coordinated_fdi"}


def _load(d, sid, tek=False):
    out = []
    with open(d / f"{sid}.jsonl") as a, open(d / f"{sid}.ann.jsonl") as b:
        for x, y in zip(a, b, strict=True):
            r, n = json.loads(x), json.loads(y)
            assert [o["objectID"] for o in r["perceivedObjects"]] == [o["objectID"] for o in n["objects"]], sid
            mal = [n["label"] in NEW and o["isMalicious"] for o in n["objects"]]
            for o in r["perceivedObjects"]:
                assert o.pop("objectClassification") in ("vehicle", "unknown"), sid
            bad = [o["objectID"] for o, m in zip(r["perceivedObjects"], mal) if m]
            r["perceivedObjects"] = [o for o, m in zip(r["perceivedObjects"], mal) if not m]
            if tek:
                assert len(set(bad)) == len(bad) and not set(bad) & {o["objectID"] for o in r["perceivedObjects"]}, \
                    f"{sid} ({n['timestep']}, {n['stationID']}): uydurma kimlik cakisiyor"
            if bad:
                r.pop("numberOfPerceivedObjects", None)
                n["objects"] = [o for o in n["objects"] if not o["isMalicious"]]
            out.append((n["timestep"], n["stationID"], n["label"], r, n))
    return out


def _job(a):
    src, clean, dst, r = a
    sid, row = r["scenario_id"], _inject(clean, dst, r)
    for k in ("attack_type", "attacker_ids", "inject_seed"):
        assert str(row[k]) == str(r[k]), (sid, k)
    o, n = _load(src, sid), _load(dst, sid, tek=True)
    if not NEW & set(r["attack_type"].split("+")):
        assert o == n, f"{sid}: sinif disinda kayit degisti"
        return row, 0
    # T6'da izin menzilde oldugu tikler degisir (etiket benign/saldiri kayabilir): mesaj kumesi ve durust icerik ayni kalmali
    assert len(o) == len(n), sid
    diff = 0
    for x, y in zip(o, n):
        assert x[:2] == y[:2], sid
        p, q = dict(x[3]), dict(y[3])
        p.pop("numberOfPerceivedObjects", None)
        q.pop("numberOfPerceivedObjects", None)
        ids = {v["objectID"] for v in p["perceivedObjects"]} ^ {v["objectID"] for v in q["perceivedObjects"]}
        assert not ids and p == q, f"{sid} {x[:2]}: durust icerik degisti"
        diff += x[2] != y[2]
    return row, diff


def _kimlik(a):
    """(mesaj ici cakisan T1/T6 kaydi, senaryo boyu cakisan (gonderen, kimlik)) listeleri."""
    d, sid = a
    ic, bad, ok = [], set(), set()
    with open(d / f"{sid}.ann.jsonl") as f:
        for n in map(json.loads, f):
            m = [o["objectID"] for o in n["objects"] if n["label"] in NEW and o["isMalicious"]]
            h = {o["objectID"] for o in n["objects"] if not o["isMalicious"]}
            if len(set(m)) < len(m) or h & set(m):
                ic.append((sid, n["timestep"], n["stationID"]))
            bad |= {(n["stationID"], i) for i in m}
            ok |= {(n["stationID"], i) for i in h}
    return ic, [(sid, *k) for k in sorted(bad & ok)]


def kimlik(dirs, workers):
    for d in dirs:
        with open(d / "manifest.csv") as f:
            sids = [r["scenario_id"] for r in csv.DictReader(f) if NEW & set(r["attack_type"].split("+"))]
        with Pool(workers) as pool:
            res = pool.map(_kimlik, [(d, s) for s in sids], chunksize=1)
        ic, boy = [x for r, _ in res for x in r], [x for _, r in res for x in r]
        print(f"{d.name}: T1/T6 {len(sids)} senaryo; mesaj ici cakisan kayit {len(ic)} {ic[:5]}; senaryo boyu cakisan iz {len(boy)} {boy[:5]}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=Path)
    p.add_argument("--clean", type=Path, help="kaynagin enjekte edildigi temiz akis (hata katmanlarinda clean_f<l>)")
    p.add_argument("--dst", type=Path)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--kimlik", nargs="+", type=Path, metavar="DIZIN")
    a = p.parse_args(argv)
    if a.kimlik:
        return kimlik(a.kimlik, a.workers)
    if not (a.src and a.clean and a.dst):
        p.error("--src, --clean ve --dst gerekli")
    with open(a.src / "manifest.csv") as f:
        old = list(csv.DictReader(f))
    a.dst.mkdir(parents=True)                                   # var olan surumun ustune yazma
    with Pool(a.workers) as pool:
        res = pool.map(_job, [(a.src, a.clean, a.dst, r) for r in old], chunksize=1)
    with open(a.dst / "manifest.csv", "w", newline="") as f:    # en son: manifest varsa surum tamamdir
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, restval="")
        w.writeheader()
        w.writerows(row for row, _ in res)
    print(f"{a.dst.name}: {len(res)} senaryo, T1/T6 disi birebir (sinif haric); T1/T6'da etiketi degisen mesaj {sum(d for _, d in res)}")


if __name__ == "__main__":
    main()
