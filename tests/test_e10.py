"""E10 (Y6): v4 saldiri modeli, onbellek tazeligi, GNN pencere modu, beklenen-gorus grafi (sentetik; CARLA gerekmez)."""
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pytest

from test_injector import make_cpm
from attack_injector import AttackerFleet, AttackInjector, RAMP_MPS, DRIFT_RAD_S, SENSOR_RANGE_M
from cpm_encoder import cpm_to_dict, PerceivedObject
from world_frame import ego_to_world_xy, latlon_to_en


def _pose(c):
    r = c.managementContainer.referencePosition
    return np.array(latlon_to_en(r.latitude, r.longitude))


def _obj_world(c):
    r = c.managementContainer.referencePosition
    h = c.stationDataContainer.vehicleData.heading
    return {o.objectID: np.array(ego_to_world_xy(r.latitude, r.longitude, h, o.xDistance, o.yDistance))
            for o in c.perceivedObjects}


def test_v4_t2_smooth_persistent_compensated():
    inj = AttackInjector("position_falsification", 7, seed=5, model="v4")
    offs, prev = [], None
    for t in range(600):
        clean = make_cpm(7, t, e=0.8 * t, n=0.0)          # 8 m/s doguya
        out = inj.inject(clean)[0]
        off = _pose(out) - _pose(clean)
        if prev is not None:                               # tik basina ofset degisimi: rampa + donme ust siniri
            assert np.linalg.norm(off - prev) <= (RAMP_MPS + 80 * DRIFT_RAD_S) * 0.1 + 1e-6
        prev = off
        offs.append(np.linalg.norm(off))
        cw, ow = _obj_world(clean), _obj_world(out)
        for k, w in ow.items():                            # telafi: kalan nesnelerin dunya konumu dogru (yuvarlama 0.01 m)
            assert np.linalg.norm(w - cw[k]) < 0.05
        for o in out.perceivedObjects:
            assert math.hypot(o.xDistance, o.yDistance) <= SENSOR_RANGE_M
        assert out.label == "position_falsification"
    D = inj._t2["D"]
    assert 20 <= D <= 80 and abs(offs[-1] - D) < 1e-3 and offs[0] < 1.0   # kalici; rampadan baslar


def test_v3_t2_unchanged_redraws_each_message():
    a = AttackInjector("position_falsification", 7, seed=5)
    b = AttackInjector("position_falsification", 7, seed=5, model="v3")
    offs = []
    for t in range(5):
        ca, cb = a.inject(make_cpm(7, t))[0], b.inject(make_cpm(7, t))[0]
        assert cpm_to_dict(ca) == cpm_to_dict(cb)
        offs.append(np.linalg.norm(_pose(ca) - _pose(make_cpm(7, t))))
    assert len({round(x, 3) for x in offs}) == 5                            # eski davranis: her mesajda yeni ofset


def test_v4_sybil_real_identity_benign_pseudonyms_persistent():
    fleet = AttackerFleet(1.0, "sybil", [1000, 1001, 1002, 1003], seed=2, model="v4")
    last = {}
    for t in range(100):
        clean = make_cpm(1000, t, e=0.5 * t)
        outs = fleet.inject(1000, clean)
        assert outs[0].stationID == 1000 and outs[0].label == "benign"
        assert cpm_to_dict(outs[0])["perceivedObjects"] == cpm_to_dict(clean)["perceivedObjects"]
        for c in outs[1:]:
            assert c.label == "sybil"
            off = _pose(c) - _pose(clean)
            if c.stationID in last:
                assert np.linalg.norm(off - last[c.stationID]) <= 30 * DRIFT_RAD_S * 0.1 + 1e-6
            last[c.stationID] = off
            assert 5 - 1e-6 <= np.linalg.norm(off) <= 30 + 1e-6
    assert len(last) == 3


def test_v4_other_attacks_identical_to_v3():
    for at in ("ghost_vehicle", "object_pos_falsification", "replay", "coordinated_fdi"):
        f3 = AttackerFleet(1.0, at, [1, 2, 3], seed=4)
        f4 = AttackerFleet(1.0, at, [1, 2, 3], seed=4, model="v4")
        for t in range(30):
            for st in (1, 2, 3):
                a = [cpm_to_dict(c) for c in f3.inject(st, make_cpm(st, t, e=10.0 * st))]
                b = [cpm_to_dict(c) for c in f4.inject(st, make_cpm(st, t, e=10.0 * st))]
                assert a == b, at


def _write(tmp, recs, name="s00001"):
    from annotations import write_scenario
    p = tmp / f"{name}.jsonl"
    write_scenario(p, recs)
    return p


def test_cache_key_and_freshness_follow_annotation(tmp_path):
    import train_eval as te
    from annotations import ann_path
    d = cpm_to_dict(make_cpm(1, 0))
    d["label"] = "benign"
    p = _write(tmp_path, [d])
    cp = tmp_path / "c.pkl"
    cp.write_bytes(b"x")
    k1 = te._gnn_cache_path(tmp_path / "cache", p, "perception", 100.0)
    assert te._cache_fresh(cp, p)
    t = time.time() + 5
    os.utime(ann_path(p), (t, t))                         # etiket yeniden yazildi, yayimlanan dosya ayni
    assert not te._cache_fresh(cp, p)
    assert te._gnn_cache_path(tmp_path / "cache", p, "perception", 100.0) != k1


def _scenario(tmp_path, vary_speed=True):
    """Iki istasyon 30 m arayla doguya gidiyor; 1 her tikte 2'yi kendi pozunda goruyor; 2'nin nesnesi 1'in menzilinde."""
    recs = []
    for t in range(20):
        a = make_cpm(1, t, e=0.0, n=0.0, heading=90.0, objs=[
            PerceivedObject(objectID=11, xDistance=30.0, yDistance=0.0, zDistance=0.0, xSpeed=0.0, ySpeed=0.0,
                            objectClassification="vehicle", detectionConfidence=0.9, groundTruthID=2)])
        b = make_cpm(2, t, e=30.0, n=0.0, heading=90.0, objs=[
            PerceivedObject(objectID=22, xDistance=10.0, yDistance=5.0, zDistance=0.0, xSpeed=0.0, ySpeed=0.0,
                            objectClassification="vehicle", detectionConfidence=0.9, groundTruthID=99)])
        for c in (a, b):
            c.stationDataContainer.vehicleData.speed = float(t) if vary_speed else 0.0   # pencere ortalamasi gorunsun diye
            c.stationDataContainer.vehicleData.heading = 90.0
            d = cpm_to_dict(c)
            d["label"] = "benign"
            recs.append(d)
    return _write(tmp_path, recs)


def test_gnn_window_all_averages_ticks(tmp_path):
    import gnn_models as gm
    from world_frame import set_matching, MATCHING
    set_matching("deployable", 4.0)
    MATCHING["features"] = "base"
    p = _scenario(tmp_path)
    try:
        gm.set_gnn_window("tick")
        s1 = gm.build_scenario_graph_sequence(p, [], edge_mode="perception")
        gm.set_gnn_window("all")
        s2 = gm.build_scenario_graph_sequence(p, [], edge_mode="perception")
    finally:
        gm.set_gnn_window("tick")
    # ts=10: tick -> hiz 10; all -> tik 1..10 ortalamasi 5.5
    assert float(s1["snapshots"][1].x[0, 0]) == 10.0
    assert abs(float(s2["snapshots"][1].x[0, 0]) - 5.5) < 1e-5
    assert s2["snapshots"][1].edge_index.size(1) >= 1


def test_expected_graph_edges_exist_without_match_and_carry_evidence(tmp_path):
    import gnn_models as gm
    from world_frame import set_matching, MATCHING
    set_matching("deployable", 4.0)
    MATCHING["features"] = "base"
    p = _scenario(tmp_path, vary_speed=False)            # nesne hizi 0 = istasyon hizi (dv maliyeti yok)
    s = gm.build_scenario_graph_sequence(p, [], edge_mode="expected", proximity_threshold_m=80.0)
    sn = s["snapshots"][1]
    E = {tuple(e): sn.edge_attr[i].tolist() for i, e in enumerate(sn.edge_index.t().tolist())}
    assert set(E) == {(0, 1), (1, 0)}                     # iki yon, eslesmeden bagimsiz
    assert sn.edge_attr.shape[1] == gm.EXPECT_EDGE_DIM
    seen, resid, conf, refuted = E[(0, 1)][:4]            # 1 -> 2: 1, 2'yi kendi pozunda goruyor
    assert seen == 1.0 and resid < 1.0 and conf == 0.0 and refuted == 1.0   # 2'nin nesnesini 1 gormuyor
    assert E[(1, 0)][0] == 0.0                            # 2'nin nesnesi 1'in pozunda degil
