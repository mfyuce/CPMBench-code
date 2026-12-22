"""
CPMBench gercekcilik katmanlari (R1, K1 ve K2). CARLA gerekmez; temiz akis + dunya gercegi uzerinde cevrimdisi calisir.

1) `faults`  saldirisiz algi hatalari (hakem 2-7). TEMIZ akisa, saldiri enjeksiyonundan ONCE uygulanir; boylece durust ve
   saldirgan istasyonlar ayni algi hatalarini tasir. Hatalar: patlamali kacirma, kisa omurlu yanlis pozitif izler, kimlik
   degisimi (iz kopmasi), nesne basina sabit konum sapmasi. Buyuklukler benzetim secimidir, gercek dedektore kalibre degildir.
   Her hata `<sid>.faults`a (satir basina JSON) yazilir (hangi nesne dustu, hangisi sahte, hangi kimlik degisti); yayimlanan kayitta iz yok.
2) `cps`     ETSI CPM uretim kurallari (Thandavarayan 2020, s. 2): T_GenCpm = 0.1 s'de kontrol; nesne, yeni ise, son dahil
   edilisinden beri > 4 m ya da > 0.5 m/s degistiyse ya da >= 1 s gectiyse konur; nesne yoksa da 1 s'de bir CPM gider.
   Enjeksiyondan SONRA, yayimlanan v3 akisina uygulanir. Cikti iki kurgu:
     <out>/wire  telden gecen seyrek mesajlar (yayimlanacak katman, UPER'e cevrilebilir)
     <out>/ldm   alicinin yerel haritasi: her gondericinin son 1 s'de gelen nesneleri, sabit hizla o tike tasinmis. Dedektorler
                 bunu okur (matching/plausibility/graf kodu ayni tikteki istasyonlari karsilastirir, degismez).
   Saldirgan da kurallara uyar. Tetik GERCEK algidan hesaplanir (T2/T3/T5'in her mesajda yeniden cekilen ofseti tetiklemez:
   yoksa mesaj hizi tek basina saldiriyi ele verirdi); uydurma nesneler (T1/T6) kendi izleriyle ayni kurala girer ve tetikler.
   T7 (nesne silme): saldirgan kurallari gizledigi nesne YOKMUS gibi uygular (gizli nesne mesaj tetiklemez). Durust gonderenin
   o nesneyi koyacagi an ("vadesi"), hicbir sey gizlemeyen bir karsilikla izlenir (gizlenmeden onceki gonderimler dahil); vadesi gelmis gizli nesne, gonderilen ilk mesajda saldiri sayilir ve
   `removedObjects`e yazilir. Vadesi gelmemis nesnenin yoklugu kurala uygundur, o mesaj benign kalir.
   T4: saldirgan, 10 tik once GONDERDIGI mesajlari ayni icerikle yeniden gonderir.

  python scripts/realism_layers.py faults --clean-dir E1/clean --out-dir E1/clean_f1 --level 1 --workers 32
  python scripts/inject_offline.py --clean-dir E1/clean_f1 --out-dir E1/v3_f1 --plan E1/v3_t3fix/manifest.csv --seed 42
  python scripts/realism_layers.py cps --data-dir E1/v3_t3fix --clean-dir E1/clean --out-dir E1/v3_cps --workers 32
"""

import argparse
import csv
import json
import math
import random
import shutil
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from annotations import hold_sensors, iter_public, read_scenario, scenario_files, scenario_id, scenario_path, write_scenario, ann_path   # noqa: E402
from attack_injector import SENSOR_RANGE_M, _conf_for_dist, _free_id                            # noqa: E402
from world_frame import ego_to_world_xy, ego_yaw, en_to_latlon, latlon_to_en, world_to_ego_xy   # noqa: E402

TICK_S = 0.1
GDT_MOD = 65536
MIN_DP_M, MIN_DV_MPS, MAX_GAP_TICKS = 4.0, 0.5, 10
RULE_SETS = ("k1", "ts103324")
# T_AddSensorInformation = 1000 ms (md. 6.1.2.2, Ek F): liste ilk mesajda, sonra son gonderiminden en az 1 s gecince SIRADAKI mesajda. Tek basina mesaj
# tetiklemez: takma adin mesajlari sahibinin tiklerinde ciktigindan araligi durustten ayrilir, iz olurdu.
SENSOR_INFO_TICKS = 10
MIN_DYAW_RAD, YAW_MIN_MPS, GROUP_GAP_TICKS = math.radians(4.0), 0.5, 5      # yalniz ts103324
TYPE_A = ("pedestrian", "bicycle")
# etiketi nesneye bagli saldirilar: o nesne mesaja girmediyse mesaj benign
FABRICATING = ("ghost_vehicle", "coordinated_fdi", "object_speed_inconsistent", "object_speed_consistent")

# p_start: iz basina tik basina kacirma patlamasi baslama olasiligi; miss_len, fp_len: ortalama uzunluk (tik);
# fp_rate: istasyon basina tik basina yeni yanlis iz; id_sw: iz basina tik basina kimlik degisimi; bias_sd: m, eksen basina
FAULT_LEVELS = {
    1: {"p_start": 0.02, "miss_len": 5.0, "fp_rate": 0.02, "fp_len": 5.0, "id_sw": 0.005, "bias_sd": 0.3},
    2: {"p_start": 0.05, "miss_len": 7.0, "fp_rate": 0.05, "fp_len": 8.0, "id_sw": 0.02, "bias_sd": 0.6},
}


def _geom(rng, mean):
    """Ortalamasi `mean` olan geometrik uzunluk (>= 1 tik)."""
    return 1 if mean <= 1 else 1 + int(math.log(1.0 - rng.random()) / math.log(1.0 - 1.0 / mean))


# ── 1) Algi hatalari ─────────────────────────────────────────────────────────

def apply_faults(recs, level, seed):
    """Temiz kayitlar -> (hatali kayitlar, hata gunlugu). Girdiyi degistirmez; kayit sayisi ve sirasi ayni."""
    P = FAULT_LEVELS[level]
    by_st = defaultdict(list)
    for i, r in enumerate(recs):
        by_st[r["stationID"]].append(i)
    out, log = list(recs), []
    for st, idx in sorted(by_st.items()):
        rng = random.Random(f"{seed}:{st}:faults")
        idx.sort(key=lambda i: recs[i]["timestep"])
        used = {o["objectID"] for i in idx for o in recs[i]["perceivedObjects"]}
        state, fps = {}, []
        for i in idx:
            r = recs[i]
            ts = r["timestep"]
            objs, ev = [], {"missed": [], "false_positive": [], "id_switch": []}
            for o in r["perceivedObjects"]:
                oid = o["objectID"]
                s = state.get(oid)
                if s is None:
                    s = state[oid] = {"id": oid, "until": -1, "b": (rng.gauss(0, P["bias_sd"]), rng.gauss(0, P["bias_sd"]))}
                if ts >= s["until"] and rng.random() < P["p_start"]:
                    s["until"] = ts + _geom(rng, P["miss_len"])
                if ts < s["until"]:
                    ev["missed"].append(oid)
                    continue
                if rng.random() < P["id_sw"]:
                    new = _free_id(rng, used)
                    used.add(new)
                    ev["id_switch"].append([s["id"], new])
                    s["id"] = new
                o = dict(o, objectID=s["id"], xDistance=round(o["xDistance"] + s["b"][0], 2),
                         yDistance=round(o["yDistance"] + s["b"][1], 2))
                objs.append(o)
            if rng.random() < P["fp_rate"]:
                d, a = rng.uniform(5.0, 75.0), rng.uniform(0, 2 * math.pi)
                fid = _free_id(rng, used)
                used.add(fid)
                fps.append({"id": fid, "x": d * math.cos(a), "y": d * math.sin(a), "vx": rng.gauss(0, 2.0),
                            "vy": rng.gauss(0, 2.0), "end": ts + _geom(rng, P["fp_len"]), "t": ts})
            fps = [f for f in fps if ts < f["end"]]
            for f in fps:
                dt = (ts - f["t"]) * TICK_S
                x, y = f["x"] + f["vx"] * dt, f["y"] + f["vy"] * dt
                sd = 0.1 + 0.02 * math.hypot(x, y)
                x, y = x + rng.gauss(0, sd), y + rng.gauss(0, sd)
                objs.append({"objectID": f["id"], "xDistance": round(x, 2), "yDistance": round(y, 2), "zDistance": 0.0,
                             "xSpeed": round(f["vx"], 2), "ySpeed": round(f["vy"], 2), "objectClassification": "vehicle",
                             "detectionConfidence": _conf_for_dist(rng, math.hypot(x, y)),
                             "groundTruthID": None, "isMalicious": False, "attackType": None})
                ev["false_positive"].append(f["id"])
            out[i] = dict(r, perceivedObjects=objs, numberOfPerceivedObjects=len(objs))
            if any(ev.values()):
                log.append({"timestep": ts, "stationID": st, **ev})
    log.sort(key=lambda e: (e["timestep"], e["stationID"]))
    return out, log


def _faults_job(a):
    f, out_dir, level, seed = a
    sid = scenario_id(f)
    recs = list(iter_public(f))
    new, log = apply_faults(recs, level, f"{seed}:{sid}")
    # temiz dizin bicimi: groundTruthID satir icinde kalir (inject_offline bunu okur)
    tmp = out_dir / f"{sid}.jsonl.tmp"
    with open(tmp, "w") as fp:
        fp.writelines(json.dumps(r) + "\n" for r in new)
    tmp.replace(out_dir / f"{sid}.jsonl")
    (out_dir / f"{sid}.faults").write_text("".join(json.dumps(e) + "\n" for e in log))
    c = Counter()
    for r, n in zip(recs, new):
        c["messages"] += 1
        c["objects_in"] += len(r["perceivedObjects"])
        c["objects_out"] += len(n["perceivedObjects"])
    for e in log:
        for k in ("missed", "false_positive", "id_switch"):
            c[k] += len(e[k])
    return {"scenario_id": sid, **c}


# ── 2) ETSI uretim kurallari + alici haritasi ────────────────────────────────

def _world_objs(r):
    """objectID -> (X, Y, vX, vY), dunya cercevesinde."""
    rp, h = r["managementContainer"]["referencePosition"], r["stationDataContainer"]["vehicleData"]["heading"]
    yaw = ego_yaw(h)
    c, s = math.cos(yaw), math.sin(yaw)
    out = {}
    for o in r["perceivedObjects"]:
        X, Y = ego_to_world_xy(rp["latitude"], rp["longitude"], h, o["xDistance"], o["yDistance"])
        out[o["objectID"]] = (X, Y, o["xSpeed"] * c - o["ySpeed"] * s, o["xSpeed"] * s + o["ySpeed"] * c)
    return out


class GenerationRules:
    """Tek istasyonun CPS durumu. step(ts, izler) -> dahil edilecek objectID kumesi, ya da None (CPM yok).

    rules="k1": R1'in K1 katmani (her nesne arac gibi; yon kosulu yok). rules="ts103324": TS 103 324 V2.1.1 md. 6.1.2.3 + Ek F:
    A tipi (yaya, bisikletli) yeni ise konur; herhangi bir A nesnesi 500 ms'dir konmadiysa BUTUN A nesneleri birlikte konur.
    B tipi (arac, motosikletli) K1 kosullari + yer hizi yonu 4 derece degistiyse. Duran nesnenin hiz yonu tanimsizdir; yon kosulu
    iki hiz da YAW_MIN_MPS'nin ustundeyse uygulanir (standartta yok, bizim secimimiz)."""

    def __init__(self, rules="k1"):
        assert rules in RULE_SETS, rules
        self.full = rules == "ts103324"
        self.last, self.last_tx = {}, None

    def _type_b(self, ts, p, X, Y, vX, vY):
        if (p is None or ts - p[0] >= MAX_GAP_TICKS or math.hypot(X - p[1], Y - p[2]) > MIN_DP_M
                or abs(math.hypot(vX, vY) - p[3]) > MIN_DV_MPS):
            return True
        if not self.full or min(p[3], math.hypot(vX, vY)) <= YAW_MIN_MPS:
            return False
        d = (math.atan2(vY, vX) - p[4] + math.pi) % (2 * math.pi) - math.pi
        return abs(d) >= MIN_DYAW_RAD

    def step(self, ts, tracks, classes=None):
        a = {k for k in tracks if self.full and (classes or {}).get(k) in TYPE_A}
        inc = {k for k, t in tracks.items() if k not in a and self._type_b(ts, self.last.get(k), *t)}
        if any(k in self.last and ts - self.last[k][0] >= GROUP_GAP_TICKS for k in a):
            inc |= a
        inc |= {k for k in a if k not in self.last}
        if not inc and self.last_tx is not None and ts - self.last_tx < MAX_GAP_TICKS:
            return None
        for oid in inc:
            X, Y, vX, vY = tracks[oid]
            self.last[oid] = (ts, X, Y, math.hypot(vX, vY), math.atan2(vY, vX))
        self.last_tx = ts
        return inc


def thin(recs, true_ids, clean, rules_name="k1"):
    """Yogun yayimlanan akis -> (telden gecen kayitlar, gercek gonderen kimlikleri)."""
    clean_at = {(r["timestep"], r["stationID"]): r for r in clean}
    own = {}                                           # (ts, gercek istasyon) -> istasyonun kendi kimligiyle yayimladigi kayit
    for r, t in zip(recs, true_ids):
        if r["stationID"] == t:
            own[(r["timestep"], t)] = r
    mask, removed = {}, {}
    hides = {t for rec, t in zip(recs, true_ids) if rec.get("removedObjects")}
    for st in sorted({k[1] for k in clean_at}):
        rules, honest, due = GenerationRules(rules_name), GenerationRules(rules_name), {}
        for ts in sorted(k[0] for k in clean_at if k[1] == st):
            tracks = _world_objs(clean_at[(ts, st)])
            r = own.get((ts, st))
            cls = {o["objectID"]: o.get("objectClassification") for q in (r, clean_at[(ts, st)]) if q for o in q["perceivedObjects"]}
            if r is not None and r["label"] in ("ghost_vehicle", "coordinated_fdi"):
                real = set(tracks)
                tracks.update({k: v for k, v in _world_objs(r).items() if k not in real})
            gone = {o["objectID"]: o for o in r.get("removedObjects", [])} if r is not None else {}
            if st in hides:                            # durust karsilik: gizlenmeden ONCEKI gonderimler de sayilir
                due.update({k: gone[k] for k in honest.step(ts, tracks, cls) or () if k in gone})
            if gone:
                tracks = {k: v for k, v in tracks.items() if k not in gone}
            due = {k: v for k, v in due.items() if k not in tracks}      # yeniden gosterilen nesne artik gizli degil
            mask[(ts, st)] = rules.step(ts, tracks, cls)
            if mask[(ts, st)] is not None and due:
                removed[(ts, st)], due = list(due.values()), {}
    from attack_injector import AttackInjector
    lag = AttackInjector.REPLAY_LAG_TICKS
    out, ids, listed = [], [], {}                      # listed: yayimlanan kimlik -> sensor listesinin son gonderildigi tik
    for r, t in zip(recs, true_ids):
        m = mask.get((r["timestep"] - (lag if r["label"] == "replay" else 0), t))
        if m is None:
            continue
        alias = r.get("aliasIDs") or {}                 # T8b: maske algidaki kimlikle kurulu
        objs = [o for o in r["perceivedObjects"] if alias.get(str(o["objectID"]), o["objectID"]) in m]
        label = r["label"]
        # T1/T6/T8: uydurma ya da hizi degistirilmis nesnesi bu mesaja girmeyen CPM icerikce temizdir -> benign (T6'da menzil disi mesajla ayni kural)
        if label in FABRICATING and not any(o["isMalicious"] for o in objs):
            label = "benign"
        # T3: nesne tasimayan CPM'de saptirilan bir sey yok
        if label == "object_pos_falsification" and not objs:
            label = "benign"
        new = dict(r, perceivedObjects=objs, numberOfPerceivedObjects=len(objs), label=label)
        new.pop("removedObjects", None)
        gone = removed.get((r["timestep"], t))
        if gone or label == "object_removal":
            new["label"] = "object_removal" if gone else "benign"
            if gone:
                new["removedObjects"] = gone
        if rules_name == "ts103324" and "sensors" in new:
            if new["timestep"] - listed.get(new["stationID"], -SENSOR_INFO_TICKS) >= SENSOR_INFO_TICKS:
                listed[new["stationID"]] = new["timestep"]
            else:
                del new["sensors"]
        out.append(new)
        ids.append(t)
    return out, ids


def ldm_view(wire, true_ids):
    """Telden gecen mesajlar -> tik basina alici haritasi. Her tikte, son 1 s'de mesaji gelmis her gonderici icin bir kayit:
    poz ve nesneler dunya cercevesinde sabit hizla o tike tasinir. Mesaj gelmeyen tikin kaydi `ldmAge` > 0 ve etiketi benign
    (birimin etiketi yalniz gercekten gonderilen mesajlardan gelir); hic mesaj icermeyen 1 s pencere kayit uretmez."""
    by_st = defaultdict(dict)
    tid = {}
    for r, t in zip(hold_sensors(wire), true_ids):
        by_st[r["stationID"]][r["timestep"]] = r
        tid[r["stationID"]] = t
    rows = []
    for st, msgs in by_st.items():
        windows = {(ts + 9) // 10 for ts in msgs}
        last, held = None, {}
        for ts in range(min(msgs), max(msgs) + MAX_GAP_TICKS):
            r = msgs.get(ts)
            if r is not None:
                last = r
                for oid, w in _world_objs(r).items():
                    held[oid] = (ts, w, next(o for o in r["perceivedObjects"] if o["objectID"] == oid))
            age = ts - last["timestep"]
            if age >= MAX_GAP_TICKS or (ts + 9) // 10 not in windows:
                continue
            held = {k: v for k, v in held.items() if ts - v[0] <= MAX_GAP_TICKS}
            rp, vd = last["managementContainer"]["referencePosition"], last["stationDataContainer"]["vehicleData"]
            yaw, h = ego_yaw(vd["heading"]), vd["heading"]
            lat, lon = rp["latitude"], rp["longitude"]
            if age:
                e, n = latlon_to_en(lat, lon)
                d = vd["speed"] * age * TICK_S
                lat, lon = en_to_latlon(e + d * math.cos(yaw), n + d * math.sin(yaw))
            c, s = math.cos(yaw), math.sin(yaw)
            objs = []
            for oid, (t0, (X, Y, vX, vY), o) in held.items():
                dt = (ts - t0) * TICK_S
                x, y = world_to_ego_xy(lat, lon, h, X + vX * dt, Y + vY * dt)
                objs.append(dict(o, xDistance=round(x, 2), yDistance=round(y, 2),
                                 xSpeed=round(vX * c + vY * s, 2), ySpeed=round(-vX * s + vY * c, 2)))
            g = (last["generationDeltaTime"] + age * 100) % GDT_MOD
            mc = dict(last["managementContainer"], generationDeltaTime=g,
                      referencePosition=dict(rp, latitude=lat, longitude=lon))
            rows.append((ts, st, dict(last, timestep=ts, generationDeltaTime=g, managementContainer=mc, perceivedObjects=objs,
                                      numberOfPerceivedObjects=len(objs), label=last["label"] if age == 0 else "benign",
                                      ldmAge=age)))
            if age:
                for k in ("removedObjects", "aliasIDs"):        # T7/T8b kaydi yalniz gercekten gonderilen mesajda
                    rows[-1][2].pop(k, None)
    rows.sort(key=lambda x: x[:2])
    return [x[2] for x in rows], [tid[x[1]] for x in rows]


def stream_stats(recs, true_ids):
    """Mesaj hizi ve nesne sayisi; yalniz gercek istasyonlarin kendi mesajlari (yayimlanmis ETSI olcumleriyle karsilastirmak icin)."""
    per, hist, objs = defaultdict(list), Counter(), 0
    for r, t in zip(recs, true_ids):
        if r["stationID"] == t:
            per[t].append(r["timestep"])
            hist[len(r["perceivedObjects"])] += 1
            objs += len(r["perceivedObjects"])
    n = sum(hist.values())
    secs = sum((max(v) - min(v) + 1) * TICK_S for v in per.values())
    return {"messages": n, "station_seconds": round(secs, 1), "objects": objs,
            "le3": sum(v for k, v in hist.items() if k <= 3), "eq1": hist[1], "eq0": hist[0]}


def _cps_job(a):
    f, clean_dir, out_dir, rules_name = a
    sid = scenario_id(f)
    recs = read_scenario(f)
    tids = [x["trueStationID"] for x in iter_public(ann_path(f))]
    clean = list(iter_public(scenario_path(clean_dir, sid)))
    wire, wid = thin(recs, tids, clean, rules_name)
    write_scenario(out_dir / "wire" / f"{sid}.jsonl", wire, wid)
    ldm, lid = ldm_view(wire, wid)
    write_scenario(out_dir / "ldm" / f"{sid}.jsonl", ldm, lid)
    d, w = stream_stats(recs, tids), stream_stats(wire, wid)
    return {"scenario_id": sid, **{f"dense_{k}": v for k, v in d.items()}, **{f"wire_{k}": v for k, v in w.items()}}


def _write_stats(path, rows):
    with open(path, "w", newline="") as fp:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(fp, fieldnames=keys, restval=0)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["scenario_id"]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("faults")
    f.add_argument("--clean-dir", type=Path, required=True)
    f.add_argument("--level", type=int, choices=sorted(FAULT_LEVELS), required=True)
    f.add_argument("--seed", type=int, default=2026)
    c = sub.add_parser("cps")
    c.add_argument("--data-dir", type=Path, required=True)
    c.add_argument("--clean-dir", type=Path, required=True, help="enjeksiyonun girdisi olan temiz akis (faults varsa onun ciktisi)")
    c.add_argument("--rules", choices=RULE_SETS, default="k1", help="ts103324: A/B nesne tipi ve yon kosulu (sensor deneyi)")
    for q in (f, c):
        q.add_argument("--out-dir", type=Path, required=True)
        q.add_argument("--workers", type=int, default=8)
    a = p.parse_args(argv)
    src = a.clean_dir if a.cmd == "faults" else a.data_dir
    files = scenario_files(src)
    if not files:
        sys.exit(f"senaryo yok: {src}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.cmd == "faults":
        job, jobs = _faults_job, [(x, a.out_dir, a.level, a.seed) for x in files]
    else:
        for d in ("wire", "ldm"):
            (a.out_dir / d).mkdir(exist_ok=True)
            if (a.data_dir / "manifest.csv").exists():
                shutil.copy(a.data_dir / "manifest.csv", a.out_dir / d / "manifest.csv")
        job, jobs = _cps_job, [(x, a.clean_dir, a.out_dir, a.rules) for x in files]
    with Pool(a.workers) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    _write_stats(a.out_dir / "stats.csv", rows)
    t = Counter()
    for r in rows:
        t.update({k: v for k, v in r.items() if k != "scenario_id"})
    if a.cmd == "faults":
        n = t["objects_in"]
        print(f"{len(rows)} senaryo, duzey {a.level}: kacirma {t['missed']/n:.3f}, mesaj basina yanlis pozitif "
              f"{t['false_positive']/t['messages']:.3f}, kimlik degisimi/nesne {t['id_switch']/n:.4f}")
    else:
        for k in ("dense", "wire"):
            m = t[f"{k}_messages"]
            print(f"{k}: {m/t[f'{k}_station_seconds']:.2f} CPM/s, {t[f'{k}_objects']/m:.2f} nesne/CPM, "
                  f"<=3 nesne %{100*t[f'{k}_le3']/m:.1f}, 1 nesne %{100*t[f'{k}_eq1']/m:.1f}, bos %{100*t[f'{k}_eq0']/m:.1f}")


if __name__ == "__main__":
    main()
