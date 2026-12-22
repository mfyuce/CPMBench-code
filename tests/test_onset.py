"""Rastgele saldiri baslangici: varsayilan ve onset=50 eski cikti; baslangictan once saldiri ve takma ad yok."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import inject_offline as io_
import mk_onset as M
from annotations import read_scenario
from attack_injector import ATTACK_TYPES
from test_uyum import GOLDEN, _sha, clean                      # noqa: F401


@pytest.mark.parametrize("t", ATTACK_TYPES)
def test_onset_50_eski_ciktiyla_ayni(clean, tmp_path, t):      # noqa: F811
    a = io_.inject_scenario(clean, tmp_path / "a", t, 0.5, 7)
    b = io_.inject_scenario(clean, tmp_path / "b", t, 0.5, 7, onset=50)
    assert _sha(tmp_path / "a") == _sha(tmp_path / "b")
    assert "onset" not in a and b["onset"] == 50


@pytest.mark.parametrize("t", ATTACK_TYPES)
def test_baslangictan_once_temiz(clean, tmp_path, t):          # noqa: F811
    io_.inject_scenario(clean, tmp_path / "s", t, 0.5, 7)
    row = io_.inject_scenario(clean, tmp_path / "n", t, 0.5, 7, onset=57)
    M.denetle(tmp_path / "s", tmp_path / "n", row, 57)
    assert row["n_attack_records"] > 0


def test_cekilis_sabit_ve_aralikta():
    s = [f"s{i:05d}" for i in range(504)]
    a = M.onsets(s)
    assert a == M.onsets(s[::-1]) and min(a.values()) >= 50 and max(a.values()) <= 600 and len(set(a.values())) > 250
