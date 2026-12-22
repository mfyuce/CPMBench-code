"""R1 deney 3: `e9_tune.py e8 --test-dataset` egitim/val/esigi --dataset'ten alir, yalniz test bolmesini ikinci veriden okur.
Sentetik CPM satirlari; load_split ve nbr_table yamanir (veri dosyasi gerekmez)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import e9_tune as E                                    # noqa: E402
from feature_extractor import FEATURE_COLS             # noqa: E402


def _rows(shift, seed):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(20):
        sid = f"s{k:05d}"
        for st in (1, 2, 3):
            mal = st == 1 and k % 2 == 0
            for t in range(0, 60, 3):
                r = {"scenario_id": sid, "station_id": st, "timestep": t, "label_bin": int(mal and t >= 30),
                     "label_str": "ghost_vehicle" if (mal and t >= 30) else "benign"}
                for i, c in enumerate(FEATURE_COLS):
                    r[c] = rng.normal() + (2.0 + shift) * r["label_bin"] * (i % 3 == 0)
                out.append(r)
    return pd.DataFrame(out)


def _split(df):
    s = sorted(df["scenario_id"].unique())
    return [df[df.scenario_id.isin(s[a:b])].copy() for a, b in ((0, 14), (14, 17), (17, 20))]


@pytest.fixture
def env(tmp_path, monkeypatch):
    data = {"A": _rows(0.0, 1), "B": _rows(-1.5, 2)}
    monkeypatch.setattr(E, "load_split", lambda ds, seed, cache, h=None, m=None: _split(data[Path(ds).name]))
    nb = lambda ds, cache: _rows(0.0, 9).assign(window=lambda d: (d.timestep + 9) // 10)[
        ["scenario_id", "station_id", "window"]].drop_duplicates().assign(nb_x=1.0 if Path(ds).name == "A" else 3.0)
    import nbr_features
    monkeypatch.setattr(nbr_features, "nbr_table", nb)
    monkeypatch.setattr(E, "_setup", lambda t: None)
    tune = tmp_path / "tune"
    tune.mkdir()
    pd.DataFrame({"family": ["lgbm_nbr"] * 2, "trial": [0, 1], "val_F1": [0.9, 0.5], "seed": [42, 42]}).to_csv(tune / "denemeler.csv")
    return tmp_path, tune


def _run(tmp, tune, name, extra=()):
    E.main(["e8", "--dataset", str(tmp / "A"), "--out", str(tmp / "out"), "--tune-out", str(tune), "--family", "lgbm_nbr",
            "--name", name, "--seed", "42", "--threads", "1", *extra])
    d = tmp / "out" / name
    return d, json.loads((d / "lgbm_nbr.json").read_text())


def test_test_dataset_trains_on_old_tests_on_new(env):
    tmp, tune = env
    d0, r0 = _run(tmp, tune, "eski")
    d1, r1 = _run(tmp, tune, "uyum", ["--test-dataset", str(tmp / "B")])
    a = pd.read_csv(d0 / "pred_units_LightGBM+komsu.csv.gz")
    e = pd.read_csv(d1 / "pred_units_LightGBM+komsu_eski.csv.gz")
    n = pd.read_csv(d1 / "pred_units_LightGBM+komsu.csv.gz")
    pd.testing.assert_frame_equal(a, e)                          # ayni model, ayni esik: eski test birebir
    assert r1["threshold"] == r0["threshold"] and r1["val_F1"] == r0["val_F1"]
    assert r1["test_F1_eski"] == r0["test_F1"]
    assert set(n.scenario_id) == set(a.scenario_id) and not np.allclose(n.p_attack, a.p_attack)


def test_test_dataset_split_mismatch_fails(env, monkeypatch):
    tmp, tune = env
    orig = E.load_split
    monkeypatch.setattr(E, "load_split", lambda ds, *x: (lambda s: s[:2] + [s[2][s[2].scenario_id != "s00019"]])(orig(ds, *x))
                        if Path(ds).name == "B" else orig(ds, *x))
    with pytest.raises(AssertionError, match="bolmesi farkli"):
        _run(tmp, tune, "bad", ["--test-dataset", str(tmp / "B")])
