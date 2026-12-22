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
    a = io_.inject_scenario(clean, tmp_path / "a", t, 0.5, 7, no_truth=True)
    b = io_.inject_scenario(clean, tmp_path / "b", t, 0.5, 7, onset=50, no_truth=True)
    assert _sha(tmp_path / "a") == _sha(tmp_path / "b")
    assert "onset" not in a and b["onset"] == 50


@pytest.mark.parametrize("t", ATTACK_TYPES)
def test_baslangictan_once_temiz(clean, tmp_path, t):          # noqa: F811
    io_.inject_scenario(clean, tmp_path / "s", t, 0.5, 7, no_truth=True)
    row = io_.inject_scenario(clean, tmp_path / "n", t, 0.5, 7, onset=57, no_truth=True)
    M.denetle(tmp_path / "s", tmp_path / "n", row, 57)
    assert row["n_attack_records"] > 0


def test_truth_yoksa_acik_hata(clean, tmp_path):               # noqa: F811
    with pytest.raises(FileNotFoundError, match="truth"):
        io_.inject_scenario(clean, tmp_path / "a", "replay", 0.5, 7)
    assert not (tmp_path / "a").exists()
    arg = ["--clean-dir", str(clean.parent), "--attack-type", "replay", "--ratio", "0.5", "--workers", "1", "--out-dir"]
    with pytest.raises(FileNotFoundError):
        io_.main(arg + [str(tmp_path / "b")])
    io_.main(arg + [str(tmp_path / "c"), "--no-truth"])
    assert (tmp_path / "c" / clean.name).exists()


def test_cekilis_sabit_ve_aralikta():
    s = [f"s{i:05d}" for i in range(504)]
    a = M.onsets(s)
    assert a == M.onsets(s[::-1]) and min(a.values()) >= 50 and max(a.values()) <= 600 and len(set(a.values())) > 250
    b = M.onsets(s, yuvarla=10)
    assert all(b[k] % 10 == 0 and 0 <= b[k] - a[k] < 10 for k in s) and max(b.values()) <= 600
