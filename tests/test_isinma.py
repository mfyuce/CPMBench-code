import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pandas as pd

import isinma_probe as I
from eval_unit import make_units


def test_kesik_kolda_takma_ad_ile_durust_istasyon_esit_yasta():
    rows = [("s", st, t, "benign", 0, 0.0 if t == t0 else 0.1, 5.0 if t < 50 else 8.0)
            for st, t0 in ((1, 0), (2, 50)) for t in range(t0, 120)]
    d = pd.DataFrame(rows, columns=["scenario_id", "station_id", "timestep", "label_str", "label_bin", "msg_dt", "n_exp_peers"])
    ayni = []
    for x in (d, I.kes(d)):
        u, c = make_units(x, ["msg_dt", "n_exp_peers"])
        u = u[u["window"] >= I.W0]
        a, b = (u[u["station_id"] == k][c].round(9).reset_index(drop=True) for k in (1, 2))
        ayni.append(a.equals(b))
    assert ayni == [False, True]
