"""mk_yeniden denetimi: uydurma nesne sirayla ayiklanir, yeni veride mesaj ici kimlik cakismasi yakalanir (v3_f2_t4fix s00357)."""
import json

import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mk_yeniden as M


def _yaz(d, nesneler, label="coordinated_fdi"):
    """nesneler: (kimlik, uydurma mi, x)"""
    d.mkdir()
    r = {"numberOfPerceivedObjects": len(nesneler),
         "perceivedObjects": [{"objectID": i, "xDistance": x, "objectClassification": "vehicle"} for i, _, x in nesneler]}
    n = {"timestep": 429, "stationID": 1249, "label": label, "objects": [{"objectID": i, "isMalicious": m} for i, m, _ in nesneler]}
    (d / "s1.jsonl").write_text(json.dumps(r) + "\n")
    (d / "s1.ann.jsonl").write_text(json.dumps(n) + "\n")
    return d


def _job(monkeypatch, src, dst):
    row = {"scenario_id": "s1", "attack_type": "coordinated_fdi", "attacker_ids": "1", "inject_seed": "1"}
    monkeypatch.setattr(M, "_inject", lambda clean, out, r: dict(r))
    return M._job((src, None, dst, row))


def test_kaynakta_cakisan_kimlik_durust_nesneyi_silmez(tmp_path, monkeypatch):
    src = _yaz(tmp_path / "a", [(25050, False, 1.0), (25050, True, 9.0)])
    dst = _yaz(tmp_path / "b", [(51188, True, 8.0), (25050, False, 1.0)])
    assert _job(monkeypatch, src, dst)[1] == 0


@pytest.mark.parametrize("yeni", [[(7, True, 8.0), (25050, False, 1.5)], [(7, True, 8.0)]])
def test_durust_nesne_degisir_ya_da_kaybolursa_yakalanir(tmp_path, monkeypatch, yeni):
    src = _yaz(tmp_path / "a", [(25050, False, 1.0), (25050, True, 9.0)])
    with pytest.raises(AssertionError, match="durust icerik"):
        _job(monkeypatch, src, _yaz(tmp_path / "b", yeni))


def test_yeni_veride_cakisma_hatadir_ve_sayilir(tmp_path, monkeypatch):
    src = _yaz(tmp_path / "a", [(25050, False, 1.0), (3, True, 9.0)])
    dst = _yaz(tmp_path / "b", [(25050, True, 8.0), (25050, False, 1.0)])
    with pytest.raises(AssertionError, match="cakisiyor"):
        _job(monkeypatch, src, dst)
    assert M._kimlik((src, "s1")) == ([], [])
    assert M._kimlik((dst, "s1")) == ([("s1", 429, 1249)], [("s1", 1249, 25050)])
