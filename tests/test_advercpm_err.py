"""advercpm_err: bilinen hatali yapay bolumde sayaclar elle hesaplanan degerleri vermeli."""
import io
import math
import random
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import advercpm_err as A                                   # noqa: E402
from realism_layers import FAULT_LEVELS, _geom              # noqa: E402

N, YAW, BIAS = 100, 90.0, (0.4, -0.2)                       # kare, gonderen yonu, (ileri, yan) sapma
MISSED = set(range(20, 25)) | {60}                          # 5 ve 1 karelik iki kacirma
FP = set(range(40, 48))                                     # 8 kare suren tek yanlis iz


def box(x, y):
    return {"location": [x, y, 0.0], "center": [0.0, 0.0, 0.7], "extent": [2.2, 0.9, 0.7], "angle": [0.0, 0.0, 0.0]}


def frames():
    out, c, s = [], math.cos(math.radians(YAW)), math.sin(math.radians(YAW))
    for k in range(N):
        ex, ey = 5.0, 0.5 * k
        fwd, lat = 20.0, 3.0
        gx, gy = ex + fwd * c - lat * s, ey + fwd * s + lat * c
        dx, dy = gx + BIAS[0] * c - BIAS[1] * s, gy + BIAS[0] * s + BIAS[1] * c
        det = {} if k in MISSED else {0: box(dx, dy)}
        if k in FP:
            det[1] = box(ex + 15.0, ey)
        out.append((2 * k, {"lidar_pose": [ex, ey, 1.8, 0.0, YAW, 0.0], "ego_speed": 5.0, "detected_objects": det,
                            # 7: gonderenin kendisi, 9: dedektor alani disi
                            "vehicles": {7: box(ex, ey), 8: box(gx, gy), 9: box(ex, ey + 90.0)}}, np.ones(len(det))))
    return out


def check(r):
    assert r["miss_rate"] == pytest.approx(6 / 100) and r["miss_len"] == pytest.approx(3.0)
    assert r["miss_start"] == pytest.approx(2 / 96)
    assert r["fp_per_msg"] == pytest.approx(8 / 100) and r["fp_len"] == pytest.approx(8.0) and r["fp_new"] == pytest.approx(0.01)
    assert (r["bias_mean_lon"], r["bias_mean_lat"]) == pytest.approx(BIAS)
    assert r["recall_20-30"] == pytest.approx(0.94) and math.isnan(r["recall_60-80"])


def test_known_errors():
    check(A.summarize([A.vehicle_stats(frames(), 4.0, 0.0)]))


def test_archive_round_trip(tmp_path):
    d = tmp_path / "Town01"
    d.mkdir()
    with tarfile.open(d / "ep1.tar.gz", "w:gz") as t:
        def add(name, data):
            i = tarfile.TarInfo(name)
            i.size = len(data)
            t.addfile(i, io.BytesIO(data))
        for veh in ("101", "-1"):                            # -1: yol kenari birimi, atlanmali
            for k, rec, sc in frames():
                add(f"ep1/{veh}/{k:06d}_preds.yaml", yaml.safe_dump(rec).encode())
                if len(sc):
                    b = io.BytesIO()
                    np.save(b, sc)
                    add(f"ep1/{veh}/{k:06d}_score.npy", b.getvalue())
    e = A._job((d / "ep1.tar.gz", [4.0], 0.0))
    assert e["vehicles"] == 1 and e["rsu"] == ["-1"]
    check(A.summarize([e["by_gate"][4.0]]))


def test_second_box_is_duplicate_not_fp():
    f = [(0, {"lidar_pose": [0, 0, 0, 0, 0, 0], "vehicles": {1: box(20, 0)},
              "detected_objects": {0: box(20.1, 0), 1: box(21.5, 0)}}, np.ones(2))]
    s, _ = A.vehicle_stats(f, 4.0, 0.0)
    assert s["dup"] == 1 and "fp" not in s


@pytest.mark.parametrize("level", sorted(FAULT_LEVELS))
def test_k2_expectation_matches_generator(level):
    """k2_expected kacirma orani, apply_faults'taki patlama kuralinin benzetimiyle ayni olmali."""
    P, rng, until, miss, n = FAULT_LEVELS[level], random.Random(1), -1, 0, 300_000
    for ts in range(n):
        if ts >= until and rng.random() < P["p_start"]:
            until = ts + _geom(rng, P["miss_len"])
        miss += ts < until
    assert miss / n == pytest.approx(A.k2_expected(level)["miss_rate"], rel=0.05)
