"""
Cevrimdisi saldiri enjeksiyonu (E0c): temiz senaryolar (`clean/<sid>.jsonl`, saldirisiz, groundTruthID dahil)
-> yayimlanan `v3/<sid>.jsonl` + `v3/<sid>.ann.jsonl` + `v3/manifest.csv`.

CARLA gerekmez; ayni temiz senaryoya farkli tip/oran/tohum uygulanabilir (siddet taramasi ucuz).

  python scripts/inject_offline.py --clean-dir D/clean --out-dir D/v3 --plan auto --seed 42 --workers 32
  python scripts/inject_offline.py --clean-dir D/clean --out-dir D/sweep_r05 --attack-type sybil --ratio 0.5

Sensor deneyi (S1 4): --roster <sensor_model cikti>/done ve sensor_plan.py plani. Saldirganlar plandaki cekirdek araclar; 38 gonderenli hucre
--out-dir'e, 8 gonderenli hucre --core-dir'e yazilir. 8'lik hucre 38'liginin alt kumesidir (tek enjeksiyon): kalan 30 arac temizdir.
"""

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from annotations import iter_public, scenario_files, scenario_id, write_scenario          # noqa: E402
from attack_injector import ATTACK_TYPES, EXTRA_ATTACK_TYPES, AttackerFleet, motion_library, n_attackers_for, sender_motion_library   # noqa: E402
from cpm_encoder import cpm_from_dict, cpm_to_dict                          # noqa: E402

WARMUP_TICKS = 50                     # cp_scenario_gen.WARMUP_TICKS ile ayni (ilk 5 s saldiri yok)
RATIOS = [0.125, 0.25, 0.5]           # 8 CP aracta 1 / 2 / 4 saldirgan
BENIGN_ONLY = "benign_only"
MANIFEST_FIELDS = ["scenario_id", "attack_type", "attacker_ratio", "severity", "duty", "n_stations", "n_attackers",
                   "attacker_ids", "inject_seed", "n_records", "n_attack_records", "attack_model", "core_ids"]


def make_plan(sids: List[str], seed: int) -> Dict[str, tuple]:
    """Dengeli plan: 7 sinif (benign-only + 6 saldiri) esit pay, saldirilarda oranlar dongusel."""
    rng = random.Random(seed)
    order = list(sids)
    rng.shuffle(order)
    classes = [BENIGN_ONLY] + ATTACK_TYPES
    plan, ratio_ctr = {}, defaultdict(int)
    for i, sid in enumerate(order):
        c = classes[i % len(classes)]
        if c == BENIGN_ONLY:
            plan[sid] = (c, 0.0)
        else:
            plan[sid] = (c, RATIOS[ratio_ctr[c] % len(RATIOS)])
            ratio_ctr[c] += 1
    return plan


ACC_CLIP = 20.0   # cp_scenario_gen ile ayni: |a| > 20 m/s^2 -> 0 (spawn/teleport sicramasi)


def signed_accel_from_truth(truth_path: Path) -> dict:
    """Dunya gercegi -> {(timestep, actor_id): isaretli boyuna ivme}. a = (v_t - v_{t-1}) . u_t / dt,
    u_t = yaw yonundeki birim vektor (hakem 2 #15: uretici buyuklugu yaziyordu)."""
    import math
    out, prev = {}, {}
    for t in iter_public(truth_path):
        ts = t["timestep"]
        for a in t["actors"]:
            if not a.get("cp"):
                continue
            v = (a["vx"], a["vy"])
            p = prev.get(a["id"])
            acc = 0.0
            if p is not None and ts - p[0] == 1:
                yaw = math.radians(a["yaw"])
                acc = ((v[0] - p[1][0]) * math.cos(yaw) + (v[1] - p[1][1]) * math.sin(yaw)) / 0.1
                if abs(acc) > ACC_CLIP:
                    acc = 0.0
            out[(ts, a["id"])] = acc
            prev[a["id"]] = (ts, v)
    return out


def read_roster(path: Path) -> dict:
    """sensor_model `done/<sid>.json` -> {"ids": gonderen sirasiyla istasyon kimlikleri, "mix": karisik filodaki donanim ya da None,
    "actors": sahnedeki butun aktorler}."""
    d = json.loads(Path(path).read_text())
    hw = d["hardware"]
    ids = [int(k) for k in next(iter(hw.values()))]
    return {"ids": ids, "mix": list(hw["MIX"].values()) if "MIX" in hw else None, "actors": d.get("actors", [])}


def planned_attackers(row: dict, roster: dict, n_core: int = 8) -> dict:
    """Plan satiri + gonderen listesi -> {"core", "attackers", "roster"}; donanim plandakiyle uyusmuyorsa hata (yanlis --hw-seed)."""
    ids = roster["ids"]
    if len(ids) <= n_core:
        raise ValueError(f"{row['scenario_id']}: {len(ids)} gonderen; sensor_model.py --senders all ile uretilmeli (8'lik hucre --core-dir)")
    ranks = [int(x) for x in row["attacker_ranks"].split()]
    if roster["mix"] and row["attacker_hw"].split() != [roster["mix"][k] for k in ranks]:
        raise ValueError(f"{row['scenario_id']}: saldirgan donanimi planla uyusmuyor; plan --hw-seed ile sensor_model --seed ayni mi?")
    return {"core": ids[:n_core], "attackers": [ids[k] for k in ranks], "roster": ids, "actors": roster.get("actors", [])}


def inject_scenario(clean_path: Path, out_dir: Path, attack_type: str, ratio: float,
                    seed: int, truth_path: Optional[Path] = None, severity: float = 1.0,
                    duty: Optional[tuple] = None, model: str = "v3",
                    cast: Optional[dict] = None, core_dir: Optional[Path] = None) -> dict:
    """duty=(acik_s, kapali_s): E8 aralikli saldiri (isinma sonrasi acik/kapali donem; kapalida mesaj temiz).
    attack_type 'a+b': karisik — saldirganlar sirayla a, b tiplerine atanir.
    cast: planned_attackers ciktisi; oran cekirdek uzerinden, saldirganlar sabit. core_dir: yalniz cekirdek araclarin (ve takma adlarinin)
    kayitlari, ayni enjeksiyondan."""
    recs = list(iter_public(clean_path))
    for r in recs:                                          # temiz akistaki sinif hatasi (cpm_encoder.CARLA_TYPE_MAP): R1 sahnesinde yalniz araba var
        for o in r["perceivedObjects"]:
            if o["objectClassification"] == "unknown":
                o["objectClassification"] = "vehicle"
    sid = scenario_id(clean_path)
    if truth_path is None:
        cand = clean_path.parent.parent / "truth" / f"{sid}.truth.jsonl"
        truth_path = cand if cand.exists() else None
    if truth_path is not None:
        acc = signed_accel_from_truth(truth_path)
        for r in recs:
            k = (r["timestep"], r["stationID"])
            if k in acc:
                r["stationDataContainer"]["vehicleData"]["acceleration"] = round(acc[k], 3)
    out, true_ids, row = inject_records(recs, sid, attack_type, ratio, seed, severity, duty, model, cast)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_scenario(out_dir / f"{sid}.jsonl", out, true_ids)
    if core_dir is None:
        return row
    if not cast:
        raise ValueError("core_dir icin cekirdek listesi (cast) gerekli")
    core_dir.mkdir(parents=True, exist_ok=True)
    keep, kid = core_cell(out, true_ids, cast["core"])
    write_scenario(core_dir / f"{sid}.jsonl", keep, kid)
    return dict(row, core_row=cell_counts(keep, kid))


def core_cell(recs, true_ids, core):
    """8 gonderenli hucre: yalniz cekirdek araclarin (ve takma adlarinin) kayitlari."""
    core = set(core)
    keep = [(r, t) for r, t in zip(recs, true_ids) if t in core]
    return [r for r, _ in keep], [t for _, t in keep]


def cell_counts(recs, true_ids):
    return {"n_stations": len(set(true_ids)), "n_records": len(recs), "n_attack_records": sum(r["label"] != "benign" for r in recs)}


def inject_records(recs: List[dict], sid: str, attack_type: str, ratio: float, seed: int, severity: float = 1.0,
                   duty: Optional[tuple] = None, model: str = "v3", cast: Optional[dict] = None):
    """Bellekteki temiz kayitlar -> (kayitlar, gercek gonderen kimlikleri, manifesto satiri). Disk yok; `recs` degismez."""
    stations = sorted({r["stationID"] for r in recs})
    if attack_type == BENIGN_ONLY or ratio <= 0:
        fleet = None
        attack_type, ratio = BENIGN_ONLY, 0.0
    else:
        from attack_injector import AttackInjector
        types = attack_type.split("+")
        extra = {}
        if cast:
            gone = set(stations) - set(cast["roster"])
            if gone:
                raise ValueError(f"{sid}: gonderen listesinde olmayan istasyon {sorted(gone)[:3]}")
            seen = {o.get("groundTruthID") for r in recs for o in r["perceivedObjects"]} - {None}
            extra = {"attacker_ids": cast["attackers"], "reserved_ids": seen | set(cast["roster"]) | set(cast.get("actors", []))}   # butun aktorler: takma adlar kosul ve koldan bagimsiz
        fleet = AttackerFleet(attacker_ratio=ratio, attack_type=types[0], cp_vehicle_ids=cast["core"] if cast else stations,
                              seed=seed, severity=severity, model=model, **extra)
        for i, aid in enumerate(sorted(fleet.injectors)):
            t = types[i % len(types)]
            if t != types[0]:
                inj = AttackInjector(t, aid, seed=seed + aid, severity=severity, model=model)
                inj.fleet = fleet
                fleet.injectors[aid] = inj

        sensed = any("sensorIDs" in o for r in recs for o in r["perceivedObjects"])
        if {"ghost_vehicle", "coordinated_fdi"} & set(types):
            fleet.library = (sender_motion_library if sensed else motion_library)(recs)
        if sensed:                                                                 # sensor deneyi (S1 4.2)
            from sensor_lists import SensorLibrary
            lib = SensorLibrary(recs)
            for inj in fleet.injectors.values():
                inj.sensor_lib = lib
            if duty is None and "sybil" in types:                                  # T5 takma adlari: ilk mesaj durust istasyonlardan
                first = {}
                for r in recs:
                    if not fleet.is_attacker(r["stationID"]):
                        first[r["stationID"]] = min(first.get(r["stationID"], r["timestep"]), r["timestep"])
                for inj in fleet.injectors.values():
                    if inj.attack_type == "sybil":
                        inj.sybil_first_pool = sorted(first.values())

    by_ts = defaultdict(list)
    for r in recs:
        by_ts[r["timestep"]].append(r)

    out, true_ids = [], []
    for ts in sorted(by_ts):
        for r in sorted(by_ts[ts], key=lambda x: x["stationID"]):
            st = r["stationID"]
            r = dict(r)
            r["label"] = "benign"
            on = True
            if duty is not None and ts >= WARMUP_TICKS:
                period = int(round((duty[0] + duty[1]) * 10))
                on = ((ts - WARMUP_TICKS) % period) < int(round(duty[0] * 10))
            early = fleet is not None and fleet.is_attacker(st) and getattr(fleet.injectors[st], "sybil_first_pool", None) is not None
            if fleet is not None and fleet.is_attacker(st) and (ts >= WARMUP_TICKS or early) and on:
                for c in fleet.inject(st, cpm_from_dict(r)):
                    d = cpm_to_dict(c)
                    if getattr(c, "removedObjects", None):      # T7: dataclass alani degil, diger saldirilarin kaydi degismez
                        d["removedObjects"] = c.removedObjects
                    if getattr(c, "aliasIDs", None):            # T8b: yayimlanan kimlik -> algidaki kimlik (yalniz annotation)
                        d["aliasIDs"] = {str(k): v for k, v in c.aliasIDs.items()}
                    out.append(d)
                    true_ids.append(st)
            else:
                if fleet is not None and fleet.is_attacker(st):
                    fleet.injectors[st].observe(cpm_from_dict(r))
                out.append(r)
                true_ids.append(st)

    # sensor deneyi kaydi: uydurma nesne sensor listesi tasimiyorsa alanin yoklugu etiketi ele verir (S1 4.2)
    if any("sensorIDs" in o for r in recs for o in r["perceivedObjects"]) and \
            any("sensorIDs" not in o for r in out for o in r["perceivedObjects"]):
        raise ValueError(f"{sid}: {attack_type} sensorIDs tasimayan nesne uretti; alanin yoklugu etiketi ele verir")

    attackers = sorted(fleet.injectors) if fleet else []
    return out, true_ids, {
        "scenario_id": sid, "attack_type": attack_type, "attacker_ratio": ratio,
        "severity": severity, "duty": "" if duty is None else f"{duty[0]:g},{duty[1]:g}",
        "n_stations": len(stations), "n_attackers": len(attackers),
        "attacker_ids": " ".join(map(str, attackers)), "inject_seed": seed,
        "n_records": len(out), "n_attack_records": sum(1 for r in out if r["label"] != "benign"),
        "attack_model": model, "core_ids": " ".join(map(str, cast["core"])) if cast else "",
    }


def _job(a):
    f, out, t, r, seed, sev, duty, model, cast, core_dir = a
    return inject_scenario(f, out, t, r, seed, severity=sev, duty=duty, model=model, cast=cast, core_dir=core_dir)


def main(argv: Optional[List[str]] = None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clean-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--plan", default=None, help="'auto' (dengeli) ya da CSV: scenario_id,attack_type,attacker_ratio")
    p.add_argument("--attack-type", default=None, help=f"tum senaryolara tek tip: {ATTACK_TYPES + EXTRA_ATTACK_TYPES + [BENIGN_ONLY]}")
    p.add_argument("--ratio", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--severity", type=float, default=1.0, help="E8 siddet carpani")
    p.add_argument("--duty", default=None, help="E8 aralikli saldiri 'acik_s,kapali_s' (or. 5,5)")
    p.add_argument("--attack-model", choices=["v3", "v4"], default="v3",
                   help="E10.4: v4 = T2/T5 puruzsuz kalici telafili iz, T5 gercek kimlik benign (attack_injector.ATTACK_MODELS)")
    p.add_argument("--roster", type=Path, default=None, help="sensor deneyi: sensor_model ciktisinin done/ dizini")
    p.add_argument("--core-dir", type=Path, default=None, help="sensor deneyi: 8 gonderenli hucre")
    a = p.parse_args(argv)
    if (a.roster or a.core_dir) and (not a.roster or a.plan in (None, "auto")):
        p.error("--core-dir icin --roster, --roster icin sensor_plan.py plani gerekli")

    files = scenario_files(a.clean_dir)
    if not files:
        sys.exit(f"temiz senaryo yok: {a.clean_dir}")
    sids = [scenario_id(f) for f in files]
    plan_rows = {}
    if a.plan == "auto":
        plan = make_plan(sids, a.seed)
    elif a.plan:
        with open(a.plan) as f:
            plan_rows = {r["scenario_id"]: r for r in csv.DictReader(f)}
        plan = {s: (r["attack_type"], float(r["attacker_ratio"])) for s, r in plan_rows.items()}
    elif a.attack_type:
        plan = {s: (a.attack_type, a.ratio if a.ratio is not None else 0.25) for s in sids}
    else:
        sys.exit("--plan ya da --attack-type gerekli")

    jobs = []
    for f, sid in zip(files, sids):
        if sid not in plan:
            continue
        t, r = plan[sid]
        # senaryo basina tohum: ayni plan + tohum -> ayni veri
        duty = tuple(float(x) for x in a.duty.split(",")) if a.duty else None
        jobs.append((f, a.out_dir, t, r, a.seed * 100003 + int(sid.lstrip("s") or 0), a.severity, duty, a.attack_model,
                     planned_attackers(plan_rows[sid], read_roster(a.roster / f"{sid}.json")) if a.roster else None, a.core_dir))

    with Pool(a.workers) as pool:
        rows = pool.map(_job, jobs, chunksize=1)

    rows.sort(key=lambda r: r["scenario_id"])
    for d, rr in [(a.out_dir, rows)] + ([(a.core_dir, [dict(r, **r["core_row"]) for r in rows])] if a.core_dir else []):
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rr)
    print(f"{len(rows)} senaryo -> {a.out_dir}{f' ve {a.core_dir}' if a.core_dir else ''}")


if __name__ == "__main__":
    main()
