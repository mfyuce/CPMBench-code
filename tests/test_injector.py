"""E0b: enjektor duzeltmeleri + sizinti kapi testi (sentetik CPM'ler; CARLA gerekmez)."""
import math, sys, copy, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pytest
from cpm_encoder import (CPM, PerceivedObject, ManagementContainer, ReferencePosition,
                         StationDataContainer, VehicleData, local_object_id)
from attack_injector import AttackInjector, AttackerFleet, ATTACK_TYPES, SENSOR_RANGE_M, ID_MAX
from world_frame import ego_to_world_xy


def make_cpm(st, ts, e=0.0, n=0.0, heading=45.0, objs=None):
    R = 6378137.0
    lat = 48.8566 + math.degrees(n / R)
    lon = 2.3522 + math.degrees(e / (R * math.cos(math.radians(48.8566))))
    objs = objs if objs is not None else [
        PerceivedObject(objectID=local_object_id("s", st, 100 + i), xDistance=10.0 + 5 * i,
                        yDistance=-3.0, zDistance=0.0, xSpeed=4.0, ySpeed=0.0,
                        objectClassification="vehicle", detectionConfidence=0.9,
                        groundTruthID=100 + i) for i in range(3)]
    gdt = int(ts * 100) % 65536
    return CPM(stationID=st, generationDeltaTime=gdt,
               managementContainer=ManagementContainer(st, ReferencePosition(lat, lon, 0.0), gdt),
               stationDataContainer=StationDataContainer(VehicleData(8.0, heading, 0.5, 4.5, 1.8, 1.5)),
               perceivedObjects=copy.deepcopy(objs), numberOfPerceivedObjects=len(objs),
               scenarioID="s", timestep=ts)


def run(attack, ticks=60, seed=3):
    fleet = AttackerFleet(1.0, attack, [1, 2, 3], seed=seed)
    inj = fleet.injectors[next(iter(fleet.injectors))]
    out = []
    for t in range(ticks):
        out.extend(inj.inject(make_cpm(inj.attacker_id, t)))
    return out


def all_objs(cpms):
    return [o for c in cpms for o in c.perceivedObjects]


def test_local_ids_in_ranges_and_unique_per_sender():
    ids = [local_object_id("sc", 7, a) for a in range(500, 540)]
    assert len(set(ids)) == len(ids) and all(0 <= i <= ID_MAX for i in ids)
    assert local_object_id("sc", 7, 500) == ids[0]                       # kalici
    assert [local_object_id("sc", 8, a) for a in range(500, 505)] != ids[:5]  # gonderene yerel


@pytest.mark.parametrize("attack", ["ghost_vehicle", "coordinated_fdi"])
def test_injected_ids_in_standard_range_and_not_fixed(attack):
    fleet = AttackerFleet(1.0, attack, [1, 2, 3], seed=5)
    ids = set()
    for aid in (1, 2, 3):
        for t in range(40):
            for c in fleet.inject(aid, make_cpm(aid, t, e=3.0 * aid)):
                for o in c.perceivedObjects:
                    if o.isMalicious:
                        assert 0 <= o.objectID <= ID_MAX
                        ids.add((aid, o.objectID))
    assert ids, "enjeksiyon yok"
    assert not any(i in (99999,) or 90000 <= i <= 90002 for _, i in ids)
    assert len({i for _, i in ids}) > 1 or attack == "ghost_vehicle"      # gonderenler ayni sabit kimligi kullanmaz


def test_ghost_is_persistent_track_in_range():
    cpms = run("ghost_vehicle", 40)
    g = [o for c in cpms for o in c.perceivedObjects if o.isMalicious]
    assert all(math.hypot(o.xDistance, o.yDistance) <= SENSOR_RANGE_M for o in g)
    per_id = {}
    for o in g:
        per_id.setdefault(o.objectID, []).append(o)
    assert len(per_id) <= 3 and max(len(v) for v in per_id.values()) > 10   # kalici iz


def test_t3_within_range_like_benign_no_pile_at_80():
    """Y4: sahte nesne menzil icinde + benign olcum gurultusu; tam 80 m'de yigilma yok, gurultu kuyrugu benign gibi."""
    objs = [PerceivedObject(1, 70.0, 30.0, 0.0, 0, 0, "vehicle", 0.9, groundTruthID=1)]
    inj = AttackInjector("object_pos_falsification", 1, seed=1)
    ds = [math.hypot(o.xDistance, o.yDistance) for t in range(400)
          for c in inj.inject(make_cpm(1, t, objs=objs)) for o in c.perceivedObjects]
    assert max(ds) <= SENSOR_RANGE_M + 4 * (0.1 + 0.02 * SENSOR_RANGE_M)
    assert sum(79.99 <= d <= 80.01 for d in ds) <= 2
    assert any(d > SENSOR_RANGE_M for d in ds)


def test_replay_exact_lag_and_all_time_fields_and_silent_warmup():
    inj = AttackInjector("replay", 1, seed=1)
    outs = {}
    for t in range(30):
        base = make_cpm(1, t, e=float(t))        # her tikte farkli konum -> eski/yeni ayirt edilir
        outs[t] = inj.inject(base)
    lag = AttackInjector.REPLAY_LAG_TICKS
    assert all(outs[t] == [] for t in range(lag))                       # ilk LAG tik sessiz
    c = outs[lag + 5][0]
    ref = make_cpm(1, 5, e=5.0)                                          # tam 10 tik eski
    assert c.managementContainer.referencePosition.longitude == ref.managementContainer.referencePosition.longitude
    now = make_cpm(1, lag + 5)
    assert c.timestep == lag + 5
    assert c.generationDeltaTime == now.generationDeltaTime == c.managementContainer.generationDeltaTime


def test_sybil_ids_not_attacker_plus_offset():
    fleet = AttackerFleet(1.0, "sybil", [1000, 1001, 1002, 1003], seed=2)
    ids = set()
    for t in range(5):
        for c in fleet.inject(1000, make_cpm(1000, t)):
            ids.add(c.stationID)
    assert 1000 in ids and len(ids) == 4
    assert not ({2000, 2001, 2002} & ids)                                 # eski attacker+1000+i izi yok


def test_t6_shared_world_track_consistent_and_ego_rotated():
    fleet = AttackerFleet(1.0, "coordinated_fdi", [1, 2], seed=9)
    for t in range(20):
        w = {}
        for aid, (e, n, h) in {1: (0.0, 0.0, 30.0), 2: (15.0, -10.0, 250.0)}.items():
            cpm = make_cpm(aid, t, e, n, h)
            for c in fleet.inject(aid, cpm):
                for o in c.perceivedObjects:
                    if o.isMalicious:
                        rp = c.managementContainer.referencePosition
                        w[aid] = ego_to_world_xy(rp.latitude, rp.longitude, h, o.xDistance, o.yDistance)
        if len(w) == 2:     # iki saldirgan ayni dunya noktasini rapor eder (gurultu payi)
            assert math.dist(w[1], w[2]) < 5.0
            return
    pytest.fail("iki saldirgan ayni anda enjekte etmedi")


def test_t6_out_of_range_not_injected():
    fleet = AttackerFleet(1.0, "coordinated_fdi", [1, 2], seed=9)
    fleet.inject(1, make_cpm(1, 0))                                       # iz saldirgan-1 yakinina demirlenir
    far = make_cpm(2, 0, e=500.0, n=500.0)
    out = fleet.inject(2, far)
    assert not any(o.isMalicious for c in out for o in c.perceivedObjects)


def _leak_features(o):
    """Alici-gorunur nesne alanlarindan dogrudan ayirt edici izler."""
    return (o.groundTruthID is None, o.objectID > ID_MAX)


@pytest.mark.parametrize("attack", ATTACK_TYPES)
def test_leakage_gate_no_trivial_object_trace(attack):
    """Saldirili nesnelerde groundTruthID=None disinda hicbir alan benign'den ayrismamali:
    kimlik araligi, sabit hiz/guven. (groundTruthID annotation'a tasininca tamamen kalkar.)"""
    cpms = run(attack, 80)
    mal = [o for c in cpms for o in c.perceivedObjects if o.isMalicious]
    if attack in ("ghost_vehicle", "coordinated_fdi"):
        assert mal
        assert all(0 <= o.objectID <= ID_MAX for o in mal)
        assert len({o.detectionConfidence for o in mal}) > 1             # sabit guven yok
    for c in cpms:
        assert c.managementContainer.generationDeltaTime == c.generationDeltaTime


def test_t6_reanchors_when_track_leaves_range():
    """Saldirgan ilerleyip izden uzaklasinca iz yeniden demirlenir; saldiri kaybolmaz."""
    fleet = AttackerFleet(1.0, "coordinated_fdi", [1], seed=4)
    hits = 0
    for t in range(400):
        # saldirgan 8 m/s ile kuzeye gider
        for c in fleet.inject(1, make_cpm(1, t, n=0.8 * t)):
            hits += sum(o.isMalicious for o in c.perceivedObjects)
    assert hits > 300


def test_sybil_pseudonyms_unique_across_attackers():
    """Birden cok Sybil saldirgani: takma adlar birbirine ve gercek istasyonlara cakismaz (v3 hatasi)."""
    ids = list(range(100, 108))
    for seed in range(30):
        fleet = AttackerFleet(0.5, "sybil", ids, seed=seed)
        seen = {}
        for aid in fleet.injectors:
            for c in fleet.inject(aid, make_cpm(aid, 0)):
                if c.stationID != aid:
                    assert c.stationID not in ids
                    assert c.stationID not in seen, (seed, c.stationID)
                    seen[c.stationID] = aid
        assert len(seen) == 3 * len(fleet.injectors)


def test_t7_removes_persistent_targets_and_changes_nothing_else():
    """K9: silinen hedef kalici, kalan nesneler ayni; silinen yoksa mesaj benign."""
    import json
    from cpm_encoder import cpm_to_dict
    sizes = set()
    for seed in range(12):
        inj = AttackInjector("object_removal", 1, seed=seed)
        gone = set()
        for t in range(40):
            clean = make_cpm(1, t)
            c = inj.inject(clean)[0]
            ids = [o["objectID"] for o in c.removedObjects]
            gone.add(tuple(ids))
            assert c.label == "object_removal" and ids
            assert [o for o in clean.perceivedObjects if o.objectID not in ids] == c.perceivedObjects
            assert c.numberOfPerceivedObjects == len(c.perceivedObjects) == 3 - len(ids)
            assert "removedObjects" not in json.dumps(cpm_to_dict(c))
        assert len(gone) == 1                                             # ayni hedefler
        sizes.add(len(next(iter(gone))))
        empty = inj.inject(make_cpm(1, 40, objs=[]))[0]
        assert empty.label == "benign" and not hasattr(empty, "removedObjects")
    assert sizes == {1, 2, 3}


def test_t7_retargets_after_target_is_lost():
    obj = lambda i: PerceivedObject(i, 10.0 + i, 0.0, 0.0, 1.0, 0.0, "vehicle", 0.9, groundTruthID=i)
    inj = AttackInjector("object_removal", 1, seed=0)
    inj._rm_n = 1
    first = inj.inject(make_cpm(1, 0, objs=[obj(1)]))[0]
    assert [o["objectID"] for o in first.removedObjects] == [1]
    k = AttackInjector.REMOVAL_FORGET_TICKS
    for t in range(1, k):                                                 # kisa kacirma: hedef korunur
        assert inj.inject(make_cpm(1, t, objs=[obj(2)]))[0].label == "benign"
    assert [o["objectID"] for o in inj.inject(make_cpm(1, k, objs=[obj(2)]))[0].removedObjects] == [2]


def test_ghost_moves_like_a_measured_object_for_moving_sender():
    """T1 izi (16 Ara): gonderen cercevesinde gurultusuz v*dt ilerleme yok; dunya cercevesinde yayimlanan hizla tutarli."""
    inj, last, ego, rel = AttackInjector("ghost_vehicle", 1, seed=3), {}, [], []
    for t in range(200):
        c = make_cpm(1, t)
        c.stationDataContainer.vehicleData.speed, c.stationDataContainer.vehicleData.heading = 10.0, 90.0     # doguya: x = E
        for o in inj.inject(c)[0].perceivedObjects:
            if o.isMalicious:
                p, sd = last.get(o.objectID), 0.1 + 0.02 * math.hypot(o.xDistance, o.yDistance)
                if p and p[0] == t - 1:
                    ego.append(max(abs(o.xDistance - p[1] - o.xSpeed * 0.1), abs(o.yDistance - p[2] - o.ySpeed * 0.1)))
                    rel.append((o.xDistance - p[1] - (o.xSpeed - 10.0) * 0.1) / sd)
                last[o.objectID] = (t, o.xDistance, o.yDistance)
    assert len(rel) > 100 and sum(e <= 0.02 for e in ego) / len(ego) < 0.05
    assert abs(sum(rel) / len(rel)) < 0.3 and 1.2 < (sum(r * r for r in rel) / len(rel)) ** 0.5 < 1.65    # sqrt(2)
