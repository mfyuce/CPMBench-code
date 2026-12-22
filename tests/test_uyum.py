"""R1 deney 3 (docs/R1_fren_uyum.md): uyum saglayan saldirgan A1-A3 istege bagli; kapaliyken cikti R1 ile bayt bayt ayni.
Altin ozetler bu degisiklikten ONCEKI kodla (r1/birlesik 57f24b8) test_e0c fikstur senaryosundan alindi."""
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import inject_offline as io_                                   # noqa: E402
from annotations import read_scenario                          # noqa: E402
from attack_injector import ATTACK_TYPES, A1_DIST              # noqa: E402
from test_e0c import clean_record, N_ST, N_TS                  # noqa: E402

GOLDEN = {
    "ghost_vehicle": "50d5e6fb847ea54db101905dfa7c0e58ac133ed5eff92fc83e5408160c8bdb92",
    "position_falsification": "f7a8fd955341ccffd11a8f29d7c0c3836c0b64ad5d1db9b59633a8915dbf32f2",
    "object_pos_falsification": "e875975ee780edf260d41e1b50df1802b051db7e5367deab11910fb0e7d4da33",
    "replay": "204c0d3f307e42f24ba4b4c236530ae7f35beb2d499bfc498fc2d041e7241466",
    "sybil": "f52d66d143a48431598666f9da3a40c70a50544da370c7da2f2eec259b56f73a",
    "coordinated_fdi": "5640442972a775628473dcf227de2699db6e414c48e34f8b7df7ed1c723a7eb5",
}


@pytest.fixture
def clean(tmp_path):
    d = tmp_path / "clean"
    d.mkdir()
    with open(d / "s00007.jsonl", "w") as f:
        for ts in range(N_TS):
            for st in range(1, N_ST + 1):
                f.write(json.dumps(clean_record(100 + st, ts)) + "\n")
    return d / "s00007.jsonl"


def _sha(d):
    return hashlib.sha256((d / "s00007.jsonl").read_bytes() + (d / "s00007.ann.jsonl").read_bytes()).hexdigest()


@pytest.mark.parametrize("attack", ATTACK_TYPES)
@pytest.mark.parametrize("kw", [{}, {"adaptive": ()}, {"adaptive": None, "a2_bound": None}])
def test_default_is_byte_identical_to_r1(clean, tmp_path, attack, kw):
    io_.inject_scenario(clean, tmp_path / "o", attack, 0.5, 7, **kw, no_truth=True)
    assert _sha(tmp_path / "o") == GOLDEN[attack]


@pytest.mark.parametrize("attack", ["position_falsification", "replay"])
def test_adaptive_leaves_t2_t4_unchanged(clean, tmp_path, attack):
    io_.inject_scenario(clean, tmp_path / "o", attack, 0.5, 7, adaptive=("A1", "A2", "A3"), a2_bound=2.0, no_truth=True)
    assert _sha(tmp_path / "o") == GOLDEN[attack]


def _mal(d):
    return [(r["timestep"], r["stationID"], o) for r in read_scenario(d / "s00007.jsonl")
            for o in r["perceivedObjects"] if o["isMalicious"]]


def test_a1_ghost_born_at_range_edge_moving_inward(clean, tmp_path):
    io_.inject_scenario(clean, tmp_path / "o", "ghost_vehicle", 0.5, 7, adaptive=("A1",), no_truth=True)
    first, d = {}, {}
    for t, st, o in _mal(tmp_path / "o"):
        k = (st, o["objectID"])
        first.setdefault(k, math.hypot(o["xDistance"], o["yDistance"]))
        d.setdefault(k, []).append(math.hypot(o["xDistance"], o["yDistance"]))
    assert first and all(A1_DIST[0] - 6 <= v <= A1_DIST[1] + 6 for v in first.values())   # olcum gurultusu payi
    # iceri: cogu izde uzaklik azalir
    assert sum(v[-1] < v[0] for v in d.values() if len(v) > 5) >= 0.5 * sum(len(v) > 5 for v in d.values())


def test_a1_fdi_track_born_far(clean, tmp_path):
    io_.inject_scenario(clean, tmp_path / "o", "coordinated_fdi", 0.5, 7, adaptive=("A1",), no_truth=True)
    first = {}
    for t, st, o in _mal(tmp_path / "o"):
        first.setdefault((st, o["objectID"]), math.hypot(o["xDistance"], o["yDistance"]))
    assert first and min(first.values()) > A1_DIST[0] - 6          # her gonderen izi kenardan alir


POOL = [20.0] * 50 + [40.0] * 50                                # A1' sahte havuz: iki uzaklik


def test_a1p_ghost_born_at_pool_distance(clean, tmp_path):
    io_.inject_scenario(clean, tmp_path / "o", "ghost_vehicle", 0.5, 7, adaptive=("A1",), a1_pool=POOL, no_truth=True)
    first = {}
    for t, st, o in _mal(tmp_path / "o"):
        first.setdefault((st, o["objectID"]), math.hypot(o["xDistance"], o["yDistance"]))
    assert first and all(min(abs(v - 20), abs(v - 40)) < 4 for v in first.values())
    assert any(abs(v - 20) < 4 for v in first.values()) and any(abs(v - 40) < 4 for v in first.values())


def test_a1p_fdi_first_report_within_pool(clean, tmp_path):
    io_.inject_scenario(clean, tmp_path / "o", "coordinated_fdi", 0.5, 7, adaptive=("A1",), a1_pool=POOL, no_truth=True)
    first = {}
    for t, st, o in _mal(tmp_path / "o"):
        first.setdefault((st, o["objectID"]), math.hypot(o["xDistance"], o["yDistance"]))
    assert first and max(first.values()) < 40 + 4                  # hicbir gonderen izi esiginin disinda almaz


@pytest.mark.parametrize("attack", ["position_falsification", "replay"])
def test_a1p_leaves_t2_t4_unchanged(clean, tmp_path, attack):
    io_.inject_scenario(clean, tmp_path / "o", attack, 0.5, 7, adaptive=("A1", "A2", "A3"), a2_bound=2.0, a1_pool=POOL, no_truth=True)
    assert _sha(tmp_path / "o") == GOLDEN[attack]


def test_a2_offset_constant_and_bounded(clean, tmp_path):
    from world_frame import object_world_xy
    io_.inject_scenario(clean, tmp_path / "a", "object_pos_falsification", 0.5, 7, adaptive=("A2",), a2_bound=1.5, no_truth=True)
    io_.inject_scenario(clean, tmp_path / "b", "benign_only", 0.0, 7, no_truth=True)
    honest = {(r["timestep"], r["stationID"]): r for r in read_scenario(tmp_path / "b" / "s00007.jsonl")}
    err = {}
    for r in read_scenario(tmp_path / "a" / "s00007.jsonl"):
        if r["label"] != "object_pos_falsification":
            continue
        h = honest[(r["timestep"], r["stationID"])]
        for o, q in zip(r["perceivedObjects"], h["perceivedObjects"]):
            X, Y = object_world_xy(r, o)
            X0, Y0 = object_world_xy(h, q)
            err.setdefault(o["objectID"], []).append(math.hypot(X - X0, Y - Y0))
    assert err
    for v in err.values():
        sd = 0.1 + 0.02 * 25                                   # fikstur nesneleri <= 25 m
        assert max(v) <= 1.5 + 4 * sd * math.sqrt(2)
    # R1'de ofset her mesajda yeniden cekilir (eksen basina 20 m): ortalama hata cok buyuk
    io_.inject_scenario(clean, tmp_path / "c", "object_pos_falsification", 0.5, 7, no_truth=True)
    big = []
    for r in read_scenario(tmp_path / "c" / "s00007.jsonl"):
        if r["label"] == "benign":
            continue
        h = honest[(r["timestep"], r["stationID"])]
        for o, q in zip(r["perceivedObjects"], h["perceivedObjects"]):
            big.append(math.hypot(*[a - b for a, b in zip(object_world_xy(r, o), object_world_xy(h, q))]))
    assert sum(big) / len(big) > 10


def test_a3_alias_first_message_from_honest_first_ticks(clean, tmp_path):
    io_.inject_scenario(clean, tmp_path / "o", "sybil", 0.5, 7, adaptive=("A3",), no_truth=True)
    first = {}
    from annotations import iter_public, ann_path
    p = tmp_path / "o" / "s00007.jsonl"
    for a in iter_public(ann_path(p)):
        if a["trueStationID"] != a["stationID"]:
            first.setdefault(a["stationID"], a["timestep"])
    assert first and set(first.values()) == {0}                # fiksturde durust istasyonlarin hepsi t = 0'da baslar
    io_.inject_scenario(clean, tmp_path / "r", "sybil", 0.5, 7, no_truth=True)
    first_r = {}
    for a in iter_public(ann_path(tmp_path / "r" / "s00007.jsonl")):
        if a["trueStationID"] != a["stationID"]:
            first_r.setdefault(a["stationID"], a["timestep"])
    assert set(first_r.values()) == {io_.WARMUP_TICKS}         # R1: takma adlar isinmadan sonra


ARSIV = os.environ.get("CPM_ARSIV_V3")                         # istege bagli: hakem arsivi data/v3_r1 (acik .jsonl)


@pytest.mark.skipif(not ARSIV, reason="CPM_ARSIV_V3 yok")
def test_default_reproduces_archive_scenario(tmp_path):
    """Gercek veri: temiz akis geri kurulur (temiz_geri.py), varsayilan enjektor v3_r1'i bayt bayt yeniden uretir."""
    import csv
    import temiz_geri as G
    v3 = Path(ARSIV)
    rows = {r["scenario_id"]: r for r in csv.DictReader(open(v3 / "manifest.csv"))}
    sid = os.environ.get("CPM_ARSIV_SID", "s00003")
    (tmp_path / "t" / "clean").mkdir(parents=True)
    truth = Path(os.environ.get("CPM_ARSIV_TRUTH", v3.parent / "truth"))
    (tmp_path / "t" / "truth").symlink_to(truth.resolve())
    G._job((v3, tmp_path / "t" / "clean", rows[sid]))
    assert G.verify_one((v3, tmp_path / "t" / "clean", rows[sid])) == (sid, True)
