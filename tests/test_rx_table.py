"""e9_rx_table: kosulmayan aile atlanir, yarim ya da karsilastirmada gereken aile hata verir."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import e9_rx_table as T
from e9_rx import NAME, RKEY
from sklearn.metrics import f1_score


def kur(root, fams):
    for ch in T.KANAL:
        for s in T.SEEDS:
            d = root / ch / f"s{s}"
            d.mkdir(parents=True, exist_ok=True)
            y = np.random.default_rng(s).integers(0, 2, 200)
            for i, f in enumerate(fams):
                u = pd.DataFrame({"scenario_id": [f"s{k // 20}" for k in range(200)], "receiver": 1, "station_id": range(200), "window": 0})[RKEY]
                yp = np.where(np.random.default_rng([s, i]).random(200) < 0.1 * (i + 1), 1 - y, y)
                u.assign(y_true=y, y_pred=yp).to_csv(d / f"pred_units_{NAME[f]}.csv.gz", index=False)
                (d / f"{f}.json").write_text(json.dumps({"test_F1": f1_score(y, yp), "n_test_units": 200}))


FAMS = ["lp", "lgbm_rxf", "lgbm_nbr_rxf", "lgbm_nbr"]


def test_kosulmayan_aile_atlanir(tmp_path, capsys):
    kur(tmp_path, FAMS)
    T.main(["--root", str(tmp_path), "--out", str(tmp_path / "o"), "--B", "50"])
    assert "NOT: lgbm (LightGBM)" in capsys.readouterr().out
    o, t, c = (pd.read_csv(tmp_path / "o" / f"rx_{n}.csv") for n in ("ozet", "tohum", "karsilastirma"))
    assert len(o) == 12 and len(t) == 60 and len(c) == 12
    m = o.set_index(["kanal", "aile"])["mean"]
    for r in c.itertuples():                             # fark = json F1'lerinin farki
        assert abs(r.dF1_ort - (m[r.kanal, r.A] - m[r.kanal, r.B])) < 1e-9


@pytest.mark.parametrize("fam,hepsi", [("lgbm", False), ("lgbm_nbr", True)])
def test_eksik_aile_hata(tmp_path, fam, hepsi):
    kur(tmp_path, list(NAME))
    for f in tmp_path.glob(f"*/s*/{fam}.json" if hepsi else f"kotu/s46/{fam}.json"):
        f.unlink()
    with pytest.raises(SystemExit, match=fam):
        T.aileler(tmp_path)
