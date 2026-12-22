"""E0c: annotation ayrimi, cevrimdisi enjeksiyon, saldirgan sayisi tanimi, v3 sizinti kapisi."""
import json, math, sys, collections
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pytest
from annotations import split_record, merge_record, write_scenario, read_scenario, ann_path, scenario_files
from attack_injector import ATTACK_TYPES, n_attackers_for
from cpm_encoder import cpm_from_dict, cpm_to_dict
import inject_offline as io_

R = 6378137.0
N_ST, N_TS = 8, 120


def clean_record(st, ts):
    e, n = 10.0 * st + 0.8 * ts, 5.0 * st
    lat = 48.8566 + math.degrees(n / R)
    lon = 2.3522 + math.degrees(e / (R * math.cos(math.radians(48.8566))))
    gdt = (ts * 100) % 65536
    objs = [{"objectID": (st * 37 + k * 101) % 65536, "xDistance": 8.0 + 4 * k, "yDistance": 1.5 * k,
             "zDistance": 0.0, "xSpeed": 3.0, "ySpeed": 0.1, "objectClassification": "vehicle",
             "detectionConfidence": 0.9 - 0.01 * k, "groundTruthID": 500 + k,
             "isMalicious": False, "attackType": None} for k in range(4)]
    return {"protocolVersion": 2, "messageID": 14, "stationID": st, "generationDeltaTime": gdt,
            "managementContainer": {"stationID": st, "referencePosition":
                                    {"latitude": lat, "longitude": lon, "altitude": 0.0},
                                    "generationDeltaTime": gdt},
            "stationDataContainer": {"vehicleData": {"speed": 8.0, "heading": 80.0, "acceleration": 0.3,
                                                     "length": 4.5, "width": 1.8, "height": 1.5}},
            "sensors": [{"sensorID": 3, "sensorType": "radar", "range_m": 80.0}],
            "perceivedObjects": objs, "numberOfPerceivedObjects": len(objs),
            "scenarioID": "s00007", "timestep": ts, "label": "benign"}


@pytest.fixture
def clean_dir(tmp_path):
    d = tmp_path / "clean"
    d.mkdir()
    with open(d / "s00007.jsonl", "w") as f:
        for ts in range(N_TS):
            for st in range(1, N_ST + 1):
                f.write(json.dumps(clean_record(100 + st, ts)) + "\n")
    return d


def test_split_merge_roundtrip():
    rec = clean_record(101, 3)
    pub, ann = split_record(rec)
    assert "label" not in pub
    assert all(k not in o for o in pub["perceivedObjects"] for k in ("groundTruthID", "isMalicious", "attackType"))
    assert merge_record(pub, ann) == rec


def test_cpm_dict_roundtrip():
    rec = clean_record(101, 3)
    assert cpm_to_dict(cpm_from_dict(rec)) == rec


def test_n_attackers_definition():
    assert [n_attackers_for(r, 8) for r in (0, 0.125, 0.25, 0.5)] == [0, 1, 2, 4]
    assert n_attackers_for(0.1, 8) == 1 and n_attackers_for(0.2, 8) == 2   # eski tanimda ikisi de 1


def test_plan_balanced():
    sids = [f"s{i:05d}" for i in range(700)]
    plan = io_.make_plan(sids, 1)
    c = collections.Counter(t for t, _ in plan.values())
    assert set(c.values()) == {100} and io_.BENIGN_ONLY in c
    assert all(r == 0 for t, r in plan.values() if t == io_.BENIGN_ONLY)
    assert {r for t, r in plan.values() if t != io_.BENIGN_ONLY} == set(io_.RATIOS)


@pytest.mark.parametrize("attack", ATTACK_TYPES + ["benign_only"])
def test_offline_injection_v3_gate(clean_dir, tmp_path, attack):
    out = tmp_path / "v3"
    row = io_.inject_scenario(clean_dir / "s00007.jsonl", out, attack, 0.25, seed=5, no_truth=True)
    pubs = [json.loads(l) for l in open(out / "s00007.jsonl")]
    anns = [json.loads(l) for l in open(ann_path(out / "s00007.jsonl"))]
    assert len(pubs) == len(anns) == row["n_records"]
    # yasak alanlar yayimlanan kayitta yok
    for p in pubs:
        assert "label" not in p
        for o in p["perceivedObjects"]:
            assert not ({"groundTruthID", "isMalicious", "attackType"} & set(o))
            assert 0 <= o["objectID"] <= 65535
        assert p["generationDeltaTime"] == p["managementContainer"]["generationDeltaTime"]
    keys = [(p["timestep"], p["stationID"]) for p in pubs]
    assert len(set(keys)) == len(keys)
    # isinma: ilk 50 tikte saldiri yok
    assert all(a["label"] == "benign" for a in anns if a["timestep"] < io_.WARMUP_TICKS)
    if attack == "benign_only":
        assert row["n_attackers"] == 0 and row["n_attack_records"] == 0
    else:
        assert row["n_attackers"] == 2 and row["n_attack_records"] > 0
    # okuyucu birlestirir
    merged = read_scenario(out / "s00007.jsonl")
    assert [m["label"] for m in merged] == [a["label"] for a in anns]
    assert scenario_files(out) == [out / "s00007.jsonl"]


def test_sybil_true_station_recorded(clean_dir, tmp_path):
    out = tmp_path / "v3"
    row = io_.inject_scenario(clean_dir / "s00007.jsonl", out, "sybil", 0.125, seed=5, no_truth=True)
    anns = [json.loads(l) for l in open(ann_path(out / "s00007.jsonl"))]
    aid = int(row["attacker_ids"])
    fakes = {a["stationID"] for a in anns if a["trueStationID"] == aid and a["stationID"] != aid}
    assert len(fakes) == 3


def test_cli_plan_auto_deterministic(clean_dir, tmp_path):
    for d in ("a", "b"):
        io_.main(["--clean-dir", str(clean_dir), "--out-dir", str(tmp_path / d), "--plan", "auto", "--no-truth",
                  "--seed", "3", "--workers", "1"])
    assert (tmp_path / "a" / "s00007.jsonl").read_bytes() == (tmp_path / "b" / "s00007.jsonl").read_bytes()
    assert (tmp_path / "a" / "manifest.csv").exists()


def test_signed_acceleration_from_truth(tmp_path):
    import json
    t = tmp_path / "truth.jsonl"
    with open(t, "w") as f:
        for ts, vx in enumerate([10.0, 10.5, 10.0, 40.0]):          # +5, -5, sicrama (>20 -> 0)
            f.write(json.dumps({"timestep": ts, "actors": [{"id": 7, "cp": True, "x": 0, "y": 0, "yaw": 0.0,
                                                             "vx": vx, "vy": 0.0}]}) + "\n")
    a = io_.signed_accel_from_truth(t)
    assert a[(0, 7)] == 0.0 and abs(a[(1, 7)] - 5.0) < 1e-9 and abs(a[(2, 7)] + 5.0) < 1e-9 and a[(3, 7)] == 0.0


def test_e8_receiver_metrics(clean_dir, tmp_path):
    import pandas as pd
    import e8_receiver
    out = tmp_path / "v3"
    io_.inject_scenario(clean_dir / "s00007.jsonl", out, "ghost_vehicle", 0.25, seed=5, no_truth=True)
    anns = [json.loads(l) for l in open(ann_path(out / "s00007.jsonl"))]
    units = {(a["stationID"], (a["timestep"] + 9) // 10) for a in anns}
    attackers = {a["trueStationID"] for a in anns if a["label"] != "benign"}
    perfect = pd.DataFrame([("s00007", st, w, int(st in attackers and w * 10 >= io_.WARMUP_TICKS))
                            for st, w in units], columns=["scenario_id", "station_id", "window", "y_pred"])
    man = pd.DataFrame({"scenario_id": ["s00007"], "attack_type": ["ghost_vehicle"]})
    r = e8_receiver.receiver_metrics(out, perfect, man).iloc[0]
    assert r.ghost_accept == 0.0 and r.attack_msg_accept == 0.0
    none = perfect.assign(y_pred=0)
    r0 = e8_receiver.receiver_metrics(out, none, man).iloc[0]
    assert r0.ghost_accept == 1.0 and r0.benign_obj_loss == 0.0


def test_e8_duty_cycle_and_mixed_and_severity(clean_dir, tmp_path):
    # aralikli: 5 s acik / 5 s kapali -> isinma sonrasi saldiri mesajlari yalniz acik donemlerde
    row = io_.inject_scenario(clean_dir / "s00007.jsonl", tmp_path / "d", "ghost_vehicle", 0.25, seed=5, duty=(2, 3), no_truth=True)
    anns = [json.loads(l) for l in open(ann_path(tmp_path / "d" / "s00007.jsonl"))]
    for a in anns:
        if a["label"] != "benign":
            assert ((a["timestep"] - io_.WARMUP_TICKS) % 50) < 20
    assert row["duty"] == "2,3" and row["n_attack_records"] > 0
    # karisik: iki saldirgan, iki tip
    io_.inject_scenario(clean_dir / "s00007.jsonl", tmp_path / "m", "ghost_vehicle+replay", 0.25, seed=5, no_truth=True)
    labs = {a["label"] for a in (json.loads(l) for l in open(ann_path(tmp_path / "m" / "s00007.jsonl")))}
    assert {"ghost_vehicle", "replay"} <= labs
    # T4 hic susmaz: saldirgan her tikte gonderir (eskiden saldiri basinda LAG tik bosluk vardi), gecikme ve aralikli kip dahil
    src = [json.loads(l) for l in open(clean_dir / "s00007.jsonl")]
    keys = {(r["timestep"], r["stationID"]) for r in src}
    pose = {(r["timestep"], r["stationID"]): r["managementContainer"]["referencePosition"] for r in src}
    for i, (sev, duty) in enumerate([(1.0, None), (2.0, None), (1.0, (2, 3))]):
        row = io_.inject_scenario(clean_dir / "s00007.jsonl", tmp_path / f"r{i}", "replay", 0.25, seed=5, severity=sev, duty=duty, no_truth=True)
        out = [json.loads(l) for l in open(tmp_path / f"r{i}" / "s00007.jsonl")]
        lab = [json.loads(l)["label"] for l in open(ann_path(tmp_path / f"r{i}" / "s00007.jsonl"))]
        assert {(r["timestep"], r["stationID"]) for r in out} == keys and len(out) == len(src)
        for r, l in zip(out, lab):
            lag = int(10 * sev) if l == "replay" else 0
            assert r["managementContainer"]["referencePosition"] == pose[(r["timestep"] - lag, r["stationID"])]
        assert "replay" in lab and row["n_attack_records"] == sum(l == "replay" for l in lab)
    # siddet: replay gecikmesi 2x
    from attack_injector import AttackInjector
    assert AttackInjector("replay", 1, severity=2.0).replay_lag == 20
    assert AttackInjector("replay", 1).replay_lag == 10
