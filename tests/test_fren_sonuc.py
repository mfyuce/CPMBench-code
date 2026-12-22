"""R1 deney 2 (docs/R1_fren_uyum.md): fren kurali kucuk sentetik durumda. Alici r = 1 dogu yonunde 10 m/s; gonderen 2 bir nesne bildirir."""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fren_sonuc as F                                  # noqa: E402
from world_frame import en_to_latlon                    # noqa: E402


def _msg(st, ts, e, n, heading, objs):
    lat, lon = en_to_latlon(e, n)
    p = {"stationID": st, "timestep": ts, "generationDeltaTime": ts * 100,
         "managementContainer": {"stationID": st, "referencePosition": {"latitude": lat, "longitude": lon, "altitude": 0.0},
                                 "generationDeltaTime": ts * 100},
         "stationDataContainer": {"vehicleData": {"speed": 0.0, "heading": heading, "acceleration": 0.0}},
         "perceivedObjects": [{"objectID": i, "xDistance": x, "yDistance": y, "xSpeed": vx, "ySpeed": vy} for i, x, y, vx, vy, _ in objs]}
    a = {"timestep": ts, "stationID": st, "label": "benign", "trueStationID": st,
         "objects": [{"objectID": i, "groundTruthID": g, "isMalicious": False, "attackType": None} for i, *_, g in objs]}
    return p, a


def _rx(T=60, v=10.0):
    return {1: {t: (v * t * 0.1, 0.0, 0.0, v) for t in range(T)}}      # dogu (ENU x) yonunde, yaw 0


def _table(msgs):
    return F.objects_table([m[0] for m in msgs], [m[1] for m in msgs])


def test_ttc_rule_and_geometry():
    # gonderen 2, alicinin 15 m onunde duran nesne (gonderen heading 90 = dogu, ego x = dogu): TTC 1,5 s -> tehlike
    rx = {1: {0: (0.0, 0.0, 0.0, 10.0)}}
    cases = [(15.0, 0.0, 0.0, True), (25.0, 0.0, 0.0, False),               # TTC 1,5 / 2,5
             (15.0, 1.7, 0.0, True), (15.0, 1.8, 0.0, False),               # yanal 1,75
             (-5.0, 0.0, 0.0, False), (55.0, 0.0, 30.0, False),             # arkada / 50 m otesi
             (15.0, 0.0, 10.0, False), (15.0, 0.0, 2.0, True),              # yaklasma yok / v_c 8, TTC 1,9
             (15.0, 0.0, 3.0, False), (50.0, 0.0, -20.0, True)]             # v_c 7, TTC 2,14 / tam 50 m, v_c 30
    for x, y, v, want in cases:
        msgs = [_msg(2, 0, 0.0, -0.0, 90.0, [(7, x, y, v, 0.0, 99)])]
        h, _ = F.hazards(_table(msgs), rx)
        assert h[1][0] == want, (x, y, v)


def test_own_messages_ignored_and_window():
    rx = {1: {t: (0.0, 0.0, 0.0, 10.0) for t in range(25)}}
    own = [_msg(1, 0, 0.0, 0.0, 90.0, [(7, 15.0, 0.0, 0.0, 0.0, 99)])]
    assert not any(F.hazards(_table(own), rx)[0][1].values())               # alicinin kendi mesaji sayilmaz
    other = [_msg(2, 0, 0.0, 0.0, 90.0, [(7, 15.0, 0.0, 0.0, 0.0, 99)])]
    h = F.hazards(_table(other), rx)[0][1]
    assert [t for t, v in sorted(h.items()) if v] == list(range(10))         # son 1 s: t = 0..9


def test_rising_edge_and_refractory():
    seq = {1: {t: v for t, v in enumerate([0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1])}}
    assert F.events(seq) == {1: [1, 12]}                                     # t=4 (aradan 3 tik) bastirilir, t=15 de (3 tik)


def test_matching_half_second():
    a, b = {1: [10, 40]}, {1: [15, 50]}
    assert F.unmatched(a, b) == 1 and F.unmatched(b, a) == 1                 # 10~15 eslesir (5 tik), 40-50 eslesmez
    assert F.unmatched({1: [10]}, {2: [10]}) == 1                            # farkli alici


def test_self_report_diagnostic():
    rx = {1: {0: (0.0, 0.0, 0.0, 10.0)}}
    msgs = [_msg(2, 0, 0.0, 0.0, 90.0, [(7, 15.0, 0.0, 0.0, 0.0, 1)])]       # nesnenin dunya gercegi alicinin kendisi
    h, h2 = F.hazards(_table(msgs), rx)
    assert h[1][0] and not h2[1][0]


def test_scenario_counts_end_to_end(tmp_path):
    """(i) temiz: tehlike yok. (ii) saldirgan 3 hayalet ekler -> gereksiz fren. (iii) dedektor 3'u isaretler -> geri gelir."""
    def write(d, msgs):
        d.mkdir(exist_ok=True)
        (d / "s1.jsonl").write_text("".join(json.dumps(p) + "\n" for p, _ in msgs))
        (d / "s1.ann.jsonl").write_text("".join(json.dumps(a) + "\n" for _, a in msgs))
    T = 40
    honest = [_msg(s, t, 0.0, 30.0 * s, 90.0, []) for t in range(T) for s in (1, 2, 3)]
    ghost = [_msg(3, t, 1.0 * t, 0.0, 90.0, [(9, 12.0, 0.0, 0.0, 0.0, None)]) if t >= 20 else m
             for m in honest for t in [m[0]["timestep"]] if m[0]["stationID"] == 3] + [m for m in honest if m[0]["stationID"] != 3]
    write(tmp_path / "i", honest)
    write(tmp_path / "ii", ghost)
    truth = [{"timestep": t, "actors": [{"id": s, "x": (1.0 * t if s == 1 else 0.0), "y": (0.0 if s == 1 else 30.0 * s), "yaw": 0.0,
                                          "vx": 10.0 if s == 1 else 0.0, "vy": 0.0} for s in (1, 2, 3)]} for t in range(T)]
    (tmp_path / "tr").mkdir()
    (tmp_path / "tr" / "s1.truth.jsonl").write_text("".join(json.dumps(x) + "\n" for x in truth))
    flag = {(3, w): 1 for w in range(5)}
    rows = F.scenario_counts(tmp_path / "i", tmp_path / "ii", tmp_path / "tr", {}, "s1", [("k/M", flag), ("k/yok", {})])
    r, n = rows
    assert r["n_i"] == 0 and r["n_ii"] >= 1 and r["gereksiz_ii"] == r["n_ii"] and r["kacan_ii"] == 0
    assert r["n_iii"] == 0 and r["gereksiz_iii"] == 0
    assert n["n_iii"] == n["n_ii"]
    # bilinmeyen tik: penceresi degen tikler (t..t+9) disarida
    rows = F.scenario_counts(tmp_path / "i", tmp_path / "ii", tmp_path / "tr", {"s1": [(30, 3)]}, "s1", [])
    assert rows == []
    rx = F.receivers(truth, [m[0] for m in honest], F.excluded_ticks([(30, 3)]))
    assert all(set(range(30, 40)).isdisjoint(v) for v in rx.values()) and 29 in rx[1]
