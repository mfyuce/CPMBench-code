import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np, pandas as pd
from eval_unit import make_units, per_attack_unit_f1


def _df():
    rows = []
    for sc, att in (("s1", "replay"), ("s2", None)):
        for st in (1, 2):
            for ts in range(0, 31):
                lab = att if (att and st == 2 and ts >= 15) else "benign"
                rows.append(dict(scenario_id=sc, station_id=st, timestep=ts, f=float(ts),
                                 label_bin=int(lab != "benign"), label_str=lab))
    return pd.DataFrame(rows)


def test_units_windows_labels_and_lags():
    u, cols = make_units(_df(), ["f"])
    s = u[(u.scenario_id == "s1") & (u.station_id == 2)].set_index("window")
    assert list(s.index) == [0, 1, 2, 3]                      # ts 0 | 1-10 | 11-20 | 21-30
    assert list(s.label_bin) == [0, 0, 1, 1]                  # ts>=15 saldiri -> pencere 2,3
    assert s.loc[0, "f"] == 0 and s.loc[1, "f"] == 5.5
    assert s.loc[2, "d1_f"] == 10.0 and s.loc[1, "d5_f"] == 0.0
    assert abs(s.loc[1, "cum_f"] - 2.75) < 1e-9               # (0 + 5.5) / 2
    assert set(u.scenario_attack) == {"replay", "benign_only"}
    assert cols == ["f", "d1_f", "d5_f", "cum_f"]


def test_per_attack_same_definition():
    r = per_attack_unit_f1([1, 0, 0, 0], [1, 1, 0, 1], ["replay", "replay", "benign_only", "benign_only"],
                           ["replay", "sybil"])
    assert r["replay"] == round(2 / 3, 4) and r["replay_recall"] == 1.0 and r["benign_only_FPR"] == 0.5
    assert "sybil" not in r


def test_plaus_feature_set_switch_and_cache_tag():
    import feature_extractor as fe, world_frame as wf
    try:
        fe.set_feature_set("plaus")
        assert len(fe.FEATURE_COLS) == 28 and wf.matching_tag().endswith("|plaus")
    finally:
        fe.set_feature_set("base")
    assert len(fe.FEATURE_COLS) == 20 and not wf.matching_tag().endswith("|plaus")


def test_plausibility_detects_position_jump():
    import math
    from plausibility import plausibility_for_records
    R = 6378137.0
    def rec(ts, e):
        return {"timestep": ts, "stationID": 1, "generationDeltaTime": ts * 100,
                "managementContainer": {"referencePosition": {
                    "latitude": 48.8566, "longitude": 2.3522 + math.degrees(e / (R * math.cos(math.radians(48.8566))))}},
                "stationDataContainer": {"vehicleData": {"heading": 90.0, "speed": 10.0, "acceleration": 0.0}},
                "perceivedObjects": []}
    recs = [rec(t, 1.0 * t) for t in range(5)] + [rec(5, 60.0)]      # 10 m/s doguya, sonra 55 m sicrama
    p = plausibility_for_records(recs)
    assert p[(3, 1)][0] < 0.01 and p[(3, 1)][1] < 0.01 and abs(p[(3, 1)][4] - 0.1) < 1e-9
    assert p[(5, 1)][0] > 50


def test_acc_resid_isaretli_bayrakla():
    """Frenleyen durust arac (acc = -2, hiz 0,2 m/s azaliyor): varsayilan |acc - |dv|/dt| = 4 (eski), isaretli tanim 0; onbellek etiketi ayri."""
    import world_frame as wf
    from plausibility import PLAUS_COLS, plausibility_for_records
    i = PLAUS_COLS.index("acc_resid")
    recs = [{"timestep": t, "stationID": 1, "generationDeltaTime": t * 100,
             "managementContainer": {"referencePosition": {"latitude": 48.8566, "longitude": 2.3522}},
             "stationDataContainer": {"vehicleData": {"heading": 90.0, "speed": 10.0 - 0.2 * t, "acceleration": -2.0}},
             "perceivedObjects": []} for t in range(3)]
    eski, tag = plausibility_for_records(recs)[(2, 1)], wf.matching_tag()
    assert abs(eski[i] - 4.0) < 1e-6 and "acc=" not in tag
    try:
        wf.set_acc_resid("signed")
        yeni = plausibility_for_records(recs)[(2, 1)]
        assert abs(yeni[i]) < 1e-6 and wf.matching_tag() == tag + "|acc=signed"
        assert [v for k, v in enumerate(yeni) if k != i] == [v for k, v in enumerate(eski) if k != i]
    finally:
        wf.set_acc_resid("abs")


def test_holdout_split_by_town():
    import feature_extractor as fe
    df = pd.DataFrame({"scenario_id": [f"s{i}" for i in range(40) for _ in range(3)], "x": 0})
    meta = pd.DataFrame({"scenario_id": [f"s{i}" for i in range(40)],
                         "town": ["Town04" if i % 4 == 0 else "Town05" for i in range(40)]})
    tr, va, te = fe.holdout_split(df, meta, "town", "Town04")
    assert set(te.scenario_id) == {f"s{i}" for i in range(0, 40, 4)}
    assert not (set(tr.scenario_id) | set(va.scenario_id)) & set(te.scenario_id)
    assert len(set(va.scenario_id)) > 0 and len(set(tr.scenario_id)) + len(set(va.scenario_id)) == 30
