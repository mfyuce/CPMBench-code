"""
Cevrimdisi saldiri enjeksiyonu (E0c): temiz senaryolar (`clean/<sid>.jsonl`, saldirisiz, groundTruthID dahil)
-> yayimlanan `v3/<sid>.jsonl` + `v3/<sid>.ann.jsonl` + `v3/manifest.csv`.

CARLA gerekmez; ayni temiz senaryoya farkli tip/oran/tohum uygulanabilir (siddet taramasi ucuz).

  python scripts/inject_offline.py --clean-dir D/clean --out-dir D/v3 --plan auto --seed 42 --workers 32
  (D/truth/<sid>.truth.jsonl de gerekir: isaretli ivme ondan)
  python scripts/inject_offline.py --clean-dir D/clean --out-dir D/sweep_r05 --attack-type sybil --ratio 0.5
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
from annotations import iter_public, write_scenario, scenario_files          # noqa: E402
from attack_injector import ATTACK_TYPES, EXTRA_ATTACK_TYPES, AttackerFleet, motion_library, n_attackers_for   # noqa: E402
from cpm_encoder import cpm_from_dict, cpm_to_dict                          # noqa: E402

WARMUP_TICKS = 50                     # cp_scenario_gen.WARMUP_TICKS ile ayni (ilk 5 s saldiri yok)
RATIOS = [0.125, 0.25, 0.5]           # 8 CP aracta 1 / 2 / 4 saldirgan
BENIGN_ONLY = "benign_only"
MANIFEST_FIELDS = ["scenario_id", "attack_type", "attacker_ratio", "severity", "duty", "n_stations", "n_attackers",
                   "attacker_ids", "inject_seed", "n_records", "n_attack_records", "attack_model"]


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


def inject_scenario(clean_path: Path, out_dir: Path, attack_type: str, ratio: float,
                    seed: int, truth_path: Optional[Path] = None, severity: float = 1.0,
                    duty: Optional[tuple] = None, model: str = "v3", adaptive=(), a2_bound: Optional[float] = None,
                    a1_pool=None, onset: Optional[int] = None, no_truth: bool = False) -> dict:
    """duty=(acik_s, kapali_s): E8 aralikli saldiri (isinma sonrasi acik/kapali donem; kapalida mesaj temiz).
    attack_type 'a+b': karisik — saldirganlar sirayla a, b tiplerine atanir.
    adaptive (R1 deney 3, attack_injector.ADAPTIVE): bos = R1 ile bayt bayt ayni; A2 icin a2_bound (m); a1_pool verilirse A1' (m).
    onset (mk_onset): saldirinin ilk tiki, butun saldirganlara ortak; None = WARMUP_TICKS. Verilirse donen satira "onset" eklenir.
    no_truth: dunya gercegi (clean/'in kardesi truth/<sid>.truth.jsonl) yoksa isaretli ivme kurulamaz; varsayilan hata, True = ivme temiz akistaki gibi kalir
    (truth varsa yine kullanilir)."""
    start = WARMUP_TICKS if onset is None else int(onset)
    recs = list(iter_public(clean_path))
    for r in recs:                                          # temiz akistaki sinif hatasi (cpm_encoder.CARLA_TYPE_MAP): sahnede yalniz araba var
        for o in r["perceivedObjects"]:
            if o["objectClassification"] == "unknown":
                o["objectClassification"] = "vehicle"
    sid = clean_path.name[: -len(".jsonl")]
    if truth_path is None:
        cand = clean_path.parent.parent / "truth" / f"{sid}.truth.jsonl"
        if cand.exists():
            truth_path = cand
        elif not no_truth:
            raise FileNotFoundError(f"dunya gercegi yok: {cand} (truth/ dizini {clean_path.parent.name}/ ile ayni yerde olmali; "
                                    "bilerek onsuz uretmek icin --no-truth)")
    if truth_path is not None:
        acc = signed_accel_from_truth(truth_path)
        for r in recs:
            k = (r["timestep"], r["stationID"])
            if k in acc:
                r["stationDataContainer"]["vehicleData"]["acceleration"] = round(acc[k], 3)
    stations = sorted({r["stationID"] for r in recs})
    if attack_type == BENIGN_ONLY or ratio <= 0:
        fleet = None
        attack_type, ratio = BENIGN_ONLY, 0.0
    else:
        from attack_injector import AttackInjector
        types = attack_type.split("+")
        fleet = AttackerFleet(attacker_ratio=ratio, attack_type=types[0],
                              cp_vehicle_ids=stations, seed=seed, severity=severity, model=model,
                              adaptive=adaptive, a2_bound=a2_bound, a1_pool=a1_pool)
        if {"ghost_vehicle", "coordinated_fdi"} & set(types):
            fleet.library = motion_library(recs)
        for i, aid in enumerate(sorted(fleet.injectors)):
            t = types[i % len(types)]
            if t != types[0]:
                inj = AttackInjector(t, aid, seed=seed + aid, severity=severity, model=model, adaptive=adaptive, a2_bound=a2_bound,
                                     a1_pool=a1_pool)
                inj.fleet = fleet
                fleet.injectors[aid] = inj

        if "A3" in (adaptive or ()) and duty is None and "sybil" in types:      # A3 (d0b9f83): ilk mesaj durust istasyonlardan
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
            if duty is not None and ts >= start:
                period = int(round((duty[0] + duty[1]) * 10))
                on = ((ts - start) % period) < int(round(duty[0] * 10))
            early = fleet is not None and fleet.is_attacker(st) and fleet.injectors[st].sybil_first_pool is not None
            if fleet is not None and fleet.is_attacker(st) and (ts >= start or early) and on:
                for c in fleet.inject(st, cpm_from_dict(r)):
                    d = cpm_to_dict(c)
                    if getattr(c, "removedObjects", None):      # T7: dataclass alani degil, diger saldirilarin kaydi degismez
                        d["removedObjects"] = c.removedObjects
                    out.append(d)
                    true_ids.append(st)
            else:
                if fleet is not None and fleet.is_attacker(st):
                    fleet.injectors[st].observe(cpm_from_dict(r))
                out.append(r)
                true_ids.append(st)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_scenario(out_dir / f"{sid}.jsonl", out, true_ids)
    attackers = sorted(fleet.injectors) if fleet else []
    return {
        "scenario_id": sid, "attack_type": attack_type, "attacker_ratio": ratio,
        "severity": severity, "duty": "" if duty is None else f"{duty[0]:g},{duty[1]:g}",
        "n_stations": len(stations), "n_attackers": len(attackers),
        "attacker_ids": " ".join(map(str, attackers)), "inject_seed": seed,
        "n_records": len(out), "n_attack_records": sum(1 for r in out if r["label"] != "benign"),
        "attack_model": model, **({} if onset is None else {"onset": start if fleet else ""}),
    }


def _job(a):
    f, out, t, r, seed, sev, duty, model, no_truth = a
    return inject_scenario(f, out, t, r, seed, severity=sev, duty=duty, model=model, no_truth=no_truth)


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
    p.add_argument("--no-truth", action="store_true", help="truth/ yoksa hata verme; ivme isaretli olarak duzeltilmez, cikti yayimlanan veriden FARKLI olur")
    a = p.parse_args(argv)

    files = scenario_files(a.clean_dir)
    if not files:
        sys.exit(f"temiz senaryo yok: {a.clean_dir}")
    sids = [f.name[: -len(".jsonl")] for f in files]
    if a.plan == "auto":
        plan = make_plan(sids, a.seed)
    elif a.plan:
        with open(a.plan) as f:
            plan = {r["scenario_id"]: (r["attack_type"], float(r["attacker_ratio"])) for r in csv.DictReader(f)}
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
        jobs.append((f, a.out_dir, t, r, a.seed * 100003 + int(sid.lstrip("s") or 0), a.severity, duty, a.attack_model, a.no_truth))

    with Pool(a.workers) as pool:
        rows = pool.map(_job, jobs, chunksize=1)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    with open(a.out_dir / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["scenario_id"]))
    print(f"{len(rows)} senaryo -> {a.out_dir}")


if __name__ == "__main__":
    main()
