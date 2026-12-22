"""E7: ASN.1/UPER katmani testleri (asn1tools yoksa atlanir; gercek dosyalar yoksa o testler atlanir)."""
import copy
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("asn1tools")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import asn1_cpm as A  # noqa: E402

SMOKE = Path.home() / "cpmbench_r1" / "smoke_clean"
ATTACK_DIRS = ["inj_ghost_vehicle", "inj_coordinated_fdi", "inj_replay", "inj_sybil", "inj_acc"]


def synth(**over):
    rec = {
        "protocolVersion": 2, "messageID": 14, "stationID": 115, "generationDeltaTime": 300, "timestep": 3,
        "managementContainer": {"stationID": 115, "generationDeltaTime": 300,
                                "referencePosition": {"latitude": 48.8569, "longitude": 2.3516, "altitude": 0.5}},
        "stationDataContainer": {"vehicleData": {"speed": 3.0, "heading": 359.96, "acceleration": 0.5,
                                                 "length": 4.5, "width": 1.8, "height": 1.5}},
        "sensors": [{"sensorID": 1, "sensorType": "lidar", "range_m": 50.0},
                    {"sensorID": 2, "sensorType": "camera", "range_m": 40.0},
                    {"sensorID": 3, "sensorType": "radar", "range_m": 80.0}],
        "perceivedObjects": [
            {"objectID": 0, "xDistance": 54.61, "yDistance": -7.06, "zDistance": -0.06, "xSpeed": -0.0,
             "ySpeed": 1.25, "objectClassification": "vehicle", "detectionConfidence": 0.717},
            {"objectID": 65535, "xDistance": -43.33, "yDistance": 3.19, "zDistance": 0.1, "xSpeed": -3.5,
             "ySpeed": 0.0, "objectClassification": "pedestrian", "detectionConfidence": 1.0},
            {"objectID": 7, "xDistance": 1.0, "yDistance": 2.0, "zDistance": 0.0, "xSpeed": 0.0,
             "ySpeed": 0.0, "objectClassification": "bicycle", "detectionConfidence": 0.0},
            {"objectID": 8, "xDistance": 1.0, "yDistance": 2.0, "zDistance": 0.0, "xSpeed": 0.0,
             "ySpeed": 0.0, "objectClassification": "unknown", "detectionConfidence": 0.5}],
        "numberOfPerceivedObjects": 4, "scenarioID": "s0",
    }
    rec.update(over)
    return rec


def roundtrip(rec, stats=None):
    val = A.record_to_asn1(rec, stats)
    back = A.decode(A.value_to_bytes(val))
    return val, back


def test_synthetic_roundtrip_exact():
    val, back = roundtrip(synth())
    assert back == val
    f = A.asn1_to_record_fields(back)
    assert f["heading"] == 0.0  # 359.96 -> 3600 -> 0'a sarilir
    assert [o["objectID"] for o in f["perceivedObjects"]] == [0, 65535, 7, 8]
    assert [o["objectClassification"] for o in f["perceivedObjects"]] == ["vehicle", "pedestrian", "bicycle", "unknown"]
    assert f["generationDeltaTime"] == 300  # referenceTime mod 65536 == timestep*100 mod 65536
    assert abs(f["latitude"] - 48.8569) <= 0.5e-7 + 1e-12


def test_header_and_container_ids():
    val = A.record_to_asn1(synth())
    assert val["header"] == {"protocolVersion": 2, "messageId": 14, "stationId": 115}
    assert [c["containerId"] for c in val["payload"]["cpmContainers"]] == [1, 3, 5]


def test_object_id_bounds():
    for oid in (0, 65535):
        r = synth()
        r["perceivedObjects"][0]["objectID"] = oid
        _, back = roundtrip(r)
        assert A.asn1_to_record_fields(back)["perceivedObjects"][0]["objectID"] == oid
    r = synth()
    r["perceivedObjects"][0]["objectID"] = 65536
    st = A.Stats()
    with pytest.raises(ValueError):
        A.record_to_asn1(r, st)
    assert st.clipped["objectID"] == 1


def test_out_of_range_is_reported_not_silent():
    r = synth()
    r["perceivedObjects"][0]["xDistance"] = 5000.0   # > 1310.70 m
    r["perceivedObjects"][1]["xSpeed"] = -400.0      # < -163.83 m/s
    r["perceivedObjects"][2]["detectionConfidence"] = 1.7
    st = A.Stats()
    _, back = roundtrip(r, st)
    # nesne ENU'ya doner (heading 359.96 -> 0 derece: ego x = Kuzey); tasan bilesen Y'dedir
    assert st.clipped["object.xDistance"] + st.clipped["object.yDistance"] == 1
    assert st.clipped["object.xSpeed"] + st.clipped["object.ySpeed"] == 1
    assert st.clipped["object.detectionConfidence"] == 1
    f = A.asn1_to_record_fields(back)
    assert f["perceivedObjects"][0]["xDistance"] is None  # outOfRange isaretcisi, sahte deger degil
    assert f["perceivedObjects"][1]["xSpeed"] is None


def test_enu_rotation():
    # heading 90 (Dogu): ego x ileri = ENU x (Dogu); heading 0 (Kuzey): ego x = ENU y (Kuzey)
    for hd, exp in ((90.0, (10.0, 0.0)), (0.0, (0.0, 10.0)), (180.0, (0.0, -10.0)), (270.0, (-10.0, 0.0))):
        r = synth()
        r["stationDataContainer"]["vehicleData"]["heading"] = hd
        r["perceivedObjects"][0].update(xDistance=10.0, yDistance=0.0, xSpeed=10.0, ySpeed=0.0)
        val = A.record_to_asn1(r)
        o = [c for c in val["payload"]["cpmContainers"] if c["containerId"] == 5][0]["containerData"]["perceivedObjects"][0]
        got = (o["position"]["xCoordinate"]["value"] / 100.0, o["position"]["yCoordinate"]["value"] / 100.0)
        assert got == pytest.approx(exp, abs=0.006), (hd, got)
        assert o["velocity"][1]["xVelocity"]["value"] / 100.0 == pytest.approx(exp[0], abs=0.006)
        back = A.asn1_to_record_fields(A.decode(A.value_to_bytes(val)))["perceivedObjects"][0]
        assert (back["xDistance"], back["yDistance"]) == pytest.approx((10.0, 0.0), abs=0.0072)


def test_none_goes_unavailable_and_is_counted():
    r = synth()
    r["perceivedObjects"][0]["xSpeed"] = None
    st = A.Stats()
    _, back = roundtrip(r, st)
    assert st.unavailable["object.xSpeed"] == 1
    assert A.asn1_to_record_fields(back)["perceivedObjects"][0]["xSpeed"] is None


def test_unmapped_fields_do_not_affect_encoding():
    a = A.encode(synth())
    r = synth()
    r["stationDataContainer"]["vehicleData"].update(speed=30.0, acceleration=-4.0, length=12.0)
    assert A.encode(r) == a


def test_empty_objects():
    r = synth(perceivedObjects=[], numberOfPerceivedObjects=0)
    _, back = roundtrip(r)
    assert A.asn1_to_record_fields(back)["perceivedObjects"] == []


@pytest.mark.parametrize("d", ATTACK_DIRS)
def test_real_files_roundtrip(d):
    p = SMOKE / d / "s00000.jsonl"
    if not p.exists():
        pytest.skip(f"{p} yok")
    r = A.check(p, 50)
    assert r["n"] == 50 and r["n_fail"] == 0
    assert r["n_exact"] == r["n_ok"] == 50
    assert r["n_field_mismatch"] == 0
    assert not r["stats"].clipped
    for k, e in r["max_err"].items():
        assert e <= A.BOUNDS[k][0] * (1 + 1e-9), k


def test_shadowing_true_for_occluded_sensors():
    """TS 103 324 v2.1.1 md. 7.1.6: guven golgede gecerli degilse shadowingApplies True.
    Alan 1 bit: ters deger ileti boyunu ve gidis-donusu degistirmez (onceki UPER sayilari gecerli kalir)."""
    val, back = roundtrip(synth())
    sens = [c for c in back["payload"]["cpmContainers"] if c["containerId"] == 3][0]["containerData"]
    assert len(sens) == 3 and all(s["shadowingApplies"] is True for s in sens)
    old = copy.deepcopy(val)
    for c in old["payload"]["cpmContainers"]:
        if c["containerId"] == 3:
            for s in c["containerData"]:
                s["shadowingApplies"] = False
    b_new, b_old = A.value_to_bytes(val), A.value_to_bytes(old)
    assert b_new != b_old and len(b_new) == len(b_old)
    assert A.decode(b_old) == old and A.decode(b_new) == val
