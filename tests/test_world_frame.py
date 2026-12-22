import math, sys
import pytest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from world_frame import consistency_for_timestep, consistency_for_records, object_world_xy, FEATURE_VERSION

R = 6378137.0

def rec(st, e, n, heading, world_obj, gid=7, sid="s", ts=0):
    """Gonderen ENU (e,n) konumunda; world_obj ENU nesne konumu -> ego cerceve x,y."""
    yaw = math.radians((90 - heading) % 360)
    dx, dy = world_obj[0] - e, world_obj[1] - n
    x = dx * math.cos(yaw) + dy * math.sin(yaw)
    y = -dx * math.sin(yaw) + dy * math.cos(yaw)
    return {"scenarioID": sid, "timestep": ts, "stationID": st,
            "managementContainer": {"referencePosition": {
                "latitude": 48.8566 + math.degrees(n / R),
                "longitude": 2.3522 + math.degrees(e / (R * math.cos(math.radians(48.8566))))}},
            "generationDeltaTime": 0,
            "stationDataContainer": {"vehicleData": {"heading": heading, "speed": 0.0}},
            "perceivedObjects": [{"objectID": 1, "groundTruthID": gid, "xDistance": x, "yDistance": y,
                                  "xSpeed": 0.0, "ySpeed": 0.0}]}

@pytest.fixture(autouse=True)
def oracle_mode(request):
    """Bu dosyadaki eski testler dunya-cercevesi mesafesini ORACLE eslesmesiyle sinar."""
    import world_frame as wf
    old = dict(wf.MATCHING)
    if "deployable" not in request.node.name:
        wf.set_matching("oracle")
    yield
    wf.set_matching(old["mode"], old["gate_m"])


def test_roundtrip_world_xy():
    r = rec(1, 100.0, 50.0, 30.0, (110.0, 70.0))
    wx, wy = object_world_xy(r, r["perceivedObjects"][0])
    assert abs(wx - 110.0) < 1e-3 and abs(wy - 70.0) < 1e-3

def test_same_object_different_vehicles_agrees():
    # farkli konum ve yonlerdeki iki arac ayni nesneyi goruyor: ego (x,y) cok farkli, dunya ayni
    a = rec(1, 0.0, 0.0, 0.0, (20.0, 10.0))
    b = rec(2, 40.0, -30.0, 200.0, (20.0, 10.0))
    ea, eb = a["perceivedObjects"][0], b["perceivedObjects"][0]
    assert math.hypot(ea["xDistance"] - eb["xDistance"], ea["yDistance"] - eb["yDistance"]) > 20  # eski hesap
    out = consistency_for_timestep([a, b])
    assert out[1][0] == 1.0 and out[2][0] == 1.0
    assert out[1][2] < 1e-3 and out[2][2] < 1e-3

def test_displaced_object_detected():
    a = rec(1, 0.0, 0.0, 0.0, (20.0, 10.0))
    b = rec(2, 40.0, -30.0, 200.0, (25.0, 10.0))   # 5 m kaydirilmis
    out = consistency_for_timestep([a, b])
    assert abs(out[1][2] - 5.0) < 1e-2

def test_unseen_object_zero_agreement():
    a = rec(1, 0.0, 0.0, 0.0, (20.0, 10.0), gid=1)
    b = rec(2, 40.0, -30.0, 200.0, (20.0, 10.0), gid=2)
    out = consistency_for_timestep([a, b])
    assert out[1][0] == 0.0 and out[1][2] == 0.0

def test_feature_extractor_and_gnn_share_implementation():
    import feature_extractor as fe
    a = rec(1, 0.0, 0.0, 0.0, (20.0, 10.0)); b = rec(2, 40.0, -30.0, 200.0, (21.0, 10.0))
    res = fe._compute_consistency([a, b])
    ref = consistency_for_timestep([a, b])
    for st in (1, 2):
        assert abs(res[("s", 0, st)]["pos_variance"] - ref[st][2]) < 1e-9

def test_cache_keys_carry_feature_version(tmp_path):
    import feature_extractor as fe
    (tmp_path / "x.jsonl").write_text("{}\n")
    k = fe._dataset_cache_key(tmp_path, None)
    assert FEATURE_VERSION.startswith("consistency_world") and len(k) == 16


def test_deployable_matching_without_ground_truth():
    """Deployable mod groundTruthID'ye bakmaz: kimlikler farkli/None olsa da ayni dunya noktasi eslesir."""
    import world_frame as wf
    old = dict(wf.MATCHING)
    try:
        wf.set_matching("deployable", 4.0)
        a = rec(1, 0.0, 0.0, 0.0, (20.0, 10.0), gid=None)
        b = rec(2, 40.0, -30.0, 200.0, (20.5, 10.0), gid=None)
        for r in (a, b):
            r["generationDeltaTime"] = 0
            r["stationDataContainer"]["vehicleData"]["speed"] = 0.0
            for o in r["perceivedObjects"]:
                o.update(xSpeed=0.0, ySpeed=0.0)
        b["perceivedObjects"][0]["objectID"] = 999
        cons, edges = wf.consistency_and_edges([a, b])
        assert cons[1][0] == 1.0 and abs(cons[1][2] - 0.5) < 1e-2
        wf.set_matching("oracle")
        cons_o, _ = wf.consistency_and_edges([a, b])
        assert cons_o[1][0] == 0.0       # oracle: groundTruthID None -> eslesme yok
    finally:
        wf.set_matching(old["mode"], old["gate_m"])
