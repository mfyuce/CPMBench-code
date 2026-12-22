"""
R1 ek deneyleri (docs/R1_fren_uyum.md): yayimlanan v3_r1 + annotation + manifest -> saldirisiz temiz akis (`clean/<sid>.jsonl`).

Neden: hakem arsivinde temiz akis yok (`truth_v3` arac dunya gercegidir, CPM degil); v3_r1'in uretildigi `e1_v3/clean` GPU sunucusunda.
Enjeksiyon belirlenimci oldugundan temiz akis saldiri kayitlarindan geri kurulur ve KANITLANIR: geri kurulan akis ayni manifest satiriyla
`inject_offline.inject_scenario`'dan gecirilince v3_r1 bayt bayt yeniden uretilmeli (`--dogrula`). Saldiri tipine gore geri kurma (v3 modeli,
siddet 1, aralik yok; baskasi hata):
  benign_only, saldirgan disi kayit, isinma (t < 50): kayit aynen (annotation'daki groundTruthID nesneye geri yazilir).
  T1 hayalet / T6 FDI: isMalicious nesneler atilir (mk_yeniden ile ayni kural; liste sirasi korunur).
  T2 konum: saldirgan rng'si (tohum inject_seed + kimlik) yeniden oynatilir, enlem/boylam ofseti geri alinir (ofset bir ulp icinde aranir).
  T3 nesne konumu: rng yeniden oynatilir; her nesne icin ret dongusu adayi k = 0, 1, ... ileri yonde dogrulanarak cozulur.
  T4 replay: t anindaki kayit = t + lag'daki replay kaydinin icerigi (zaman alanlari t'ye). Son `lag` tikte saldirganin temiz
     kaydi BILINMEZ: dolgu (saldirgan kaydi) yazilir ve `bilinmeyen.json`a eklenir; enjeksiyon bu kayitlari yalniz tampona alir,
     dogrulamayi etkilemez. Fren olcusu bu tikleri T4 senaryolarinda disarida birakir (fren_sonuc.py).
  T5 Sybil: takma ad kayitlari (trueStationID != stationID) atilir; gercek kimlik kaydi icerikce temizdir.

  python scripts/temiz_geri.py --v3 V/v3_r1 --out T/clean --workers 40            # T/../truth: dunya gercegi (ivme icin)
  python scripts/temiz_geri.py --v3 V/v3_r1 --out T/clean --dogrula --workers 40   # yeniden enjeksiyon v3_r1 ile bayt bayt
"""
import argparse
import csv
import filecmp
import json
import math
import random
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attack_injector import AttackInjector, SENSOR_RANGE_M         # noqa: E402
from inject_offline import WARMUP_TICKS                             # noqa: E402
from world_frame import world_to_ego_xy                             # noqa: E402

R_EARTH = 6378137.0
GDT_MOD = 65536


def _jl(p):
    with open(p) as f:
        return [json.loads(x) for x in f if x.strip()]


def _with_gt(pub, ann):
    """Yayimlanan kayit + annotation -> temiz kayit bicimi (nesnede groundTruthID). Anahtar sirasi yayimlanan kayitla ayni."""
    r = json.loads(json.dumps(pub))
    assert [o["objectID"] for o in r["perceivedObjects"]] == [o["objectID"] for o in ann["objects"]]
    for o, a in zip(r["perceivedObjects"], ann["objects"]):
        o["groundTruthID"] = a["groundTruthID"]
    return r


def _ulp_fit(target, d, base):
    """x + d == target olacak x (base'in birkac ulp cevresinde)."""
    lo = hi = base
    for _ in range(64):
        if lo + d == target:
            return lo
        if hi + d == target:
            return hi
        lo, hi = math.nextafter(lo, -math.inf), math.nextafter(hi, math.inf)
    raise ValueError("ulp arama basarisiz")


def _undo_t2(recs, rng, sev):
    """T2 (v3): _falsify_own_position ile ayni cekimler; enlem once (boylam ofseti temiz enleme bagli)."""
    for r in recs:
        off = rng.uniform(20, 80) * sev
        ang = rng.uniform(0, 2 * math.pi)
        ref = r["managementContainer"]["referencePosition"]
        lat1, lon1 = ref["latitude"], ref["longitude"]
        dlat = (off * math.sin(ang)) / R_EARTH * (180 / math.pi)
        lat0 = _ulp_fit(lat1, dlat, lat1 - dlat)
        dlon = (off * math.cos(ang)) / (R_EARTH * math.cos(math.radians(lat0))) * (180 / math.pi)
        lon0 = _ulp_fit(lon1, dlon, lon1 - dlon)
        ref["latitude"], ref["longitude"] = lat0, lon0


def T3_THR(d):
    """m; durust nesnenin dunya gercegine izin verilen uzakligi: 4 + 6 sigma, sigma = 0.1 + 0.02 d (cpm_encoder olcum gurultusu; 77 m'de
    8,1 m gozlendi). Yanlis ret adayi ofset mertebesinde (~20 m) kayar; adaylar yakindan uzaga denendigi icin esik yalniz geri izlemeyi
    tetikler."""
    return 4.0 + 6.0 * (0.1 + 0.02 * d)


def _t3_cands(xf, yf, zs, om, ref):
    """Bir nesne icin ileri yonde tutarli (k, x0, y0) adaylari; ref varsa uzaklik <= T3_THR olanlar, yakindan uzaga."""
    cands = []
    for k in range(30):
        gx, gy, nx, ny = om * zs[2 * k], om * zs[2 * k + 1], zs[2 * k + 2], zs[2 * k + 3]
        x, y = xf, yf
        for _ in range(50):                                               # x + (0.1 + 0.02 |p|) nx = xf
            sd = 0.1 + 0.02 * math.hypot(x, y)
            x, y = xf - sd * nx, yf - sd * ny
        bx, by = round(x - gx, 2), round(y - gy, 2)
        for x0, y0 in sorted(((round(bx + i / 100, 2), round(by + j / 100, 2)) for i in (-1, 0, 1) for j in (-1, 0, 1)),
                             key=lambda c: abs(c[0] - bx) + abs(c[1] - by)):   # yuvarlama sinirinda komsu kareler
            if not all(math.hypot(x0 + om * zs[2 * j], y0 + om * zs[2 * j + 1]) > SENSOR_RANGE_M for j in range(k)):
                continue
            xa, ya = x0 + gx, y0 + gy
            if math.hypot(xa, ya) <= SENSOR_RANGE_M:
                sd = 0.1 + 0.02 * math.hypot(xa, ya)
                if round(xa + sd * nx, 2) == xf and round(ya + sd * ny, 2) == yf:
                    cands.append((k, x0, y0))
                    break
    if ref is None:
        return cands
    d = [(math.hypot(c[1] - ref[0], c[2] - ref[1]), c) for c in cands]
    lim = T3_THR(math.hypot(*ref))
    return [c for e, c in sorted(d) if e <= lim]


def _undo_t3(recs, rng, sev, truth, max_steps=200000):
    """T3 (v3): _falsify_object_positions'in ters cozumu. gauss(mu, s) = mu + s*z ve z dizisi mu/s'den bagimsiz: z'ler sirayla
    rng.gauss(0, 1) ile alinir (Python gauss cift onbellegi ayni kalir). Her ret adayi k icin son konumdan geri cozulen x0 ileri yonde
    tutarlidir (k = 0 hep gecer); k'yi menzil kosulu tek basina ayirmaz ve yanlis k rng'yi kaydirir. Bu yuzden adaylar nesnenin dunya
    gercegine (groundTruthID, truth/) uzakligi T3_THR(d) icinde olanlar, yakindan uzaga; bir nesnede aday kalmazsa geri izlenir (derinlik
    oncelikli). Yeniden enjeksiyon bayt bayt ayni cikar (--dogrula); dogruluk ayrica her nesnenin truth'a uzakligiyla sinirli."""
    om = 20.0 * sev
    items = []
    for r in recs:
        rp = r["managementContainer"]["referencePosition"]
        hd = r["stationDataContainer"]["vehicleData"]["heading"]
        for o in r["perceivedObjects"]:
            g = truth.get(r["timestep"], {}).get(o.get("groundTruthID"))
            items.append((o, world_to_ego_xy(rp["latitude"], rp["longitude"], hd, g[0], g[1]) if g else None, r["timestep"]))
    stack, steps = [], 0                                                  # (rng durumu, adaylar, secilen sira)
    while len(stack) < len(items):
        steps += 1
        if steps > max_steps:
            raise ValueError("T3 geri izleme siniri")
        i = len(stack)
        o, ref, t = items[i]
        st0 = rng.getstate()
        zs = [rng.gauss(0, 1) for _ in range(64)]
        rng.setstate(st0)
        c = _t3_cands(o["xDistance"], o["yDistance"], zs, om, ref)
        stack.append([st0, c, 0])
        while stack and stack[-1][2] >= len(stack[-1][1]):                # aday kalmadi: geri izle
            stack.pop()
            if not stack:
                raise ValueError(f"T3 cozulemedi t={t} obj={o['objectID']}")
            stack[-1][2] += 1
        rng.setstate(stack[-1][0])
        for _ in range(2 * stack[-1][1][stack[-1][2]][0] + 4):            # rng secilen aday kadar ilerler
            rng.gauss(0, 1)
    for (o, _, _), (_, c, j) in zip(items, stack):
        o["xDistance"], o["yDistance"] = c[j][1], c[j][2]


def _truth_xy(path):
    """{tik: {aktor: (dogu, kuzey)}}; truth x, y dogrudan ENU (truth_denetim.py)."""
    return {t["timestep"]: {a["id"]: (a["x"], a["y"]) for a in t["actors"]} for t in _jl(path)}


def rebuild(v3: Path, row: dict, truth_dir: Path = None):
    """-> (temiz kayitlar, bilinmeyen (t, st) listesi)."""
    sid = row["scenario_id"]
    assert (row.get("attack_model") or "v3") == "v3" and not row.get("duty"), sid
    sev = float(row.get("severity") or 1)
    pubs, anns = _jl(v3 / f"{sid}.jsonl"), _jl(v3 / f"{sid}.ann.jsonl")
    assert len(pubs) == len(anns), sid
    at = row["attack_type"]
    att = set(map(int, str(row["attacker_ids"]).split())) if at != "benign_only" else set()
    seed = int(row["inject_seed"])
    clean, by_att, unknown = [], {a: [] for a in att}, []
    for p, n in zip(pubs, anns):
        assert (p["timestep"], p["stationID"]) == (n["timestep"], n["stationID"])
        true = n.get("trueStationID", n["stationID"])
        if true != p["stationID"]:                                        # T5 takma ad
            assert at == "sybil" and n["label"] == "sybil", sid
            continue
        r = _with_gt(p, n)
        if true in att and p["timestep"] >= WARMUP_TICKS:
            by_att[true].append((r, n))
        else:
            assert n["label"] == "benign", (sid, p["timestep"], p["stationID"])
            clean.append(r)
    lag = max(1, int(round(AttackInjector.REPLAY_LAG_TICKS * sev)))
    for a, lst in by_att.items():
        lst.sort(key=lambda x: x[0]["timestep"])
        recs = [r for r, _ in lst]
        if at in ("ghost_vehicle", "coordinated_fdi"):
            for r, n in lst:
                keep = [not m["isMalicious"] for m in n["objects"]]
                if not all(keep):
                    r["perceivedObjects"] = [o for o, k in zip(r["perceivedObjects"], keep) if k]
                    r["numberOfPerceivedObjects"] = len(r["perceivedObjects"])
        elif at == "position_falsification":
            assert all(n["label"] == at for _, n in lst), sid
            _undo_t2(recs, random.Random(seed + a), sev)
        elif at == "object_pos_falsification":
            assert all(n["label"] == at for _, n in lst), sid
            _undo_t3(recs, random.Random(seed + a), sev, _truth_xy(truth_dir / f"{sid}.truth.jsonl"))
        elif at == "replay":
            assert all(n["label"] == at for _, n in lst), sid
            ts = [r["timestep"] for r in recs]
            assert ts == list(range(ts[0], ts[0] + len(ts))) and ts[0] == WARMUP_TICKS, sid
            pre = {r["timestep"]: r for r in clean if r["stationID"] == a}
            new = []
            for r in recs:
                t = r["timestep"]
                q = json.loads(json.dumps(r))
                q["timestep"] = t - lag
                q["generationDeltaTime"] = q["managementContainer"]["generationDeltaTime"] = (t - lag) * 100 % GDT_MOD
                if t - lag < WARMUP_TICKS:                                # isinmadaki durust kayitla ayni olmali
                    b = pre[t - lag]
                    assert {k: v for k, v in q.items() if k != "numberOfPerceivedObjects"} == \
                        {k: v for k, v in b.items() if k != "numberOfPerceivedObjects"}, (sid, t)
                else:
                    new.append(q)
            known = {q["timestep"] for q in new}
            for r in recs[-lag:]:                                         # son lag tik: bilinmez, dolgu
                if r["timestep"] not in known:
                    new.append(r)
                    unknown.append((r["timestep"], a))
            recs = new
        elif at == "sybil":
            pass                                                          # gercek kimlik kaydi icerikce temiz
        else:
            raise ValueError(f"{sid}: beklenmeyen tip {at}")
        clean.extend(recs)
    clean.sort(key=lambda r: (r["timestep"], r["stationID"]))
    return clean, unknown


def _job(a):
    v3, out, row = a
    try:
        recs, unk = rebuild(v3, row, out.parent / "truth")
    except Exception as e:                                                # senaryo hatasi listelenir, digerleri surer
        return row["scenario_id"], f"HATA {type(e).__name__}: {e}"
    p = out / f"{row['scenario_id']}.jsonl"
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    tmp.replace(p)
    return row["scenario_id"], unk


def verify_one(a):
    """Geri kurulan temiz akis ayni manifest satiriyla enjekte edilince v3_r1 bayt bayt ayni mi."""
    v3, clean, row = a
    from mk_t4fix import _inject
    with tempfile.TemporaryDirectory() as tmp:
        got = _inject(clean, Path(tmp), row)
        same = all(filecmp.cmp(Path(tmp) / (row["scenario_id"] + s), v3 / (row["scenario_id"] + s), shallow=False)
                   for s in (".jsonl", ".ann.jsonl"))
    same = same and all(str(got[k]) == str(row[k]) for k in ("attack_type", "attacker_ids", "inject_seed", "n_records",
                                                              "n_attack_records"))
    return row["scenario_id"], same


def publish_one(a):
    """Temiz akisi yayimlanan bicimde (kayit + annotation, hepsi benign) yazar ve durma olcutunu sinar: v3_r1'deki her durust kayit
    (etiket benign, gonderen = gercek gonderen) temiz akista ayni anahtarla BIREBIR ayni (kayit ve annotation satiri) olmali."""
    v3, clean, dst, row, unk = a
    from inject_offline import inject_scenario
    sid = row["scenario_id"]
    inject_scenario(clean / f"{sid}.jsonl", dst, "benign_only", 0.0, int(row["inject_seed"]), no_truth=True)
    if unk:                                                       # T4 dolgu kayitlari yayimlanan temiz akisa girmez
        unk = {tuple(x) for x in unk}
        with open(dst / f"{sid}.jsonl") as f, open(dst / f"{sid}.ann.jsonl") as g:
            keep = [(x, y) for x, y in zip(f, g) if (json.loads(y)["timestep"], json.loads(y)["stationID"]) not in unk]
        for i, suf in enumerate((".jsonl", ".ann.jsonl")):
            (dst / f"{sid}{suf}").write_text("".join(k[i] for k in keep))

    def lines(d):
        with open(d / f"{sid}.jsonl") as f, open(d / f"{sid}.ann.jsonl") as g:
            return [(p_, q) for p_, q in zip(f.read().splitlines(), g.read().splitlines())]
    mine = {(json.loads(q)["timestep"], json.loads(q)["stationID"]): (p_, q) for p_, q in lines(dst)}
    n = bad = 0
    for p_, q in lines(v3):
        ann = json.loads(q)
        if ann["label"] != "benign" or ann.get("trueStationID", ann["stationID"]) != ann["stationID"]:
            continue
        n += 1
        bad += mine.get((ann["timestep"], ann["stationID"])) != (p_, q)
    return sid, n, bad


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--v3", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="temiz akis dizini (ust dizinde truth/ olmali)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--dogrula", action="store_true")
    p.add_argument("--sids", nargs="*", default=None)
    p.add_argument("--yayin", type=Path, default=None, help="temiz akisi yayimlanan bicimde bu dizine yaz + durust kayit denetimi")
    a = p.parse_args(argv)
    with open(a.v3 / "manifest.csv") as f:
        rows = [r for r in csv.DictReader(f) if not a.sids or r["scenario_id"] in a.sids]
    with Pool(a.workers) as pool:
        if a.yayin:
            a.yayin.mkdir(parents=True, exist_ok=True)
            unk = json.loads((a.out.parent / "bilinmeyen.json").read_text())
            res = pool.map(publish_one, [(a.v3, a.out, a.yayin, r, unk.get(r["scenario_id"])) for r in rows], chunksize=1)
            with open(a.yayin / "manifest.csv", "w") as f:
                f.write("scenario_id\n" + "".join(s + "\n" for s, _, _ in res))
            n, bad = sum(x[1] for x in res), sum(x[2] for x in res)
            print(f"durust kayit denetimi: v3_r1'de {n:,} durust kayit, temiz akistan farkli {bad} "
                  f"({sum(1 for x in res if x[2])} senaryo) -> {'UYUMLU' if not bad else 'UYUMSUZ'}")
            sys.exit(1 if bad else 0)
        if a.dogrula:
            res = pool.map(verify_one, [(a.v3, a.out, r) for r in rows], chunksize=1)
            bad = [s for s, ok in res if not ok]
            print(f"yeniden enjeksiyon: {len(res) - len(bad)}/{len(res)} senaryo v3_r1 ile bayt bayt ayni; farkli {bad[:10]}")
            sys.exit(1 if bad else 0)
        a.out.mkdir(parents=True, exist_ok=True)
        res = pool.map(_job, [(a.v3, a.out, r) for r in rows], chunksize=1)
    err = {s: u for s, u in res if isinstance(u, str)}
    if err:
        print(f"HATA {len(err)} senaryo: {err}")
        sys.exit(1)
    unk = {s: u for s, u in res if u}
    (a.out.parent / "bilinmeyen.json").write_text(json.dumps(unk, indent=0))
    print(f"{len(res)} senaryo -> {a.out}; bilinmeyen (T4 son lag tik) kayit {sum(map(len, unk.values()))} / {len(unk)} senaryo")


if __name__ == "__main__":
    main()
