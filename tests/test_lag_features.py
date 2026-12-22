"""R1 replay ek deneyi (cpmbench_audit docs/R1_replay_gecikme.md): gecikmeli tutarlilik yalniz yayimlanan alanlardan; replay saldirganinda
kazanc durust gonderenden buyuk."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import inject_offline as io_                                   # noqa: E402
from annotations import read_scenario, iter_public             # noqa: E402
from lag_features import lag_for_records                       # noqa: E402
from test_e0c import clean_record, N_ST, N_TS                  # noqa: E402


def _clean(tmp_path):
    d = tmp_path / "clean"
    d.mkdir()
    with open(d / "s00007.jsonl", "w") as f:
        for ts in range(N_TS):
            for st in range(1, N_ST + 1):
                f.write(json.dumps(clean_record(100 + st, ts)) + "\n")
    return d / "s00007.jsonl"


def test_public_fields_only(tmp_path):
    io_.inject_scenario(_clean(tmp_path), tmp_path / "o", "replay", 0.5, 7, no_truth=True)
    full = lag_for_records(read_scenario(tmp_path / "o" / "s00007.jsonl"))
    pub = lag_for_records(list(iter_public(tmp_path / "o" / "s00007.jsonl")))
    assert full == pub and len(full) > 0


def test_replay_gain_exceeds_honest(tmp_path):
    io_.inject_scenario(_clean(tmp_path), tmp_path / "o", "replay", 0.5, 7, no_truth=True)
    recs = read_scenario(tmp_path / "o" / "s00007.jsonl")
    f = lag_for_records(recs)
    lab = {(r["timestep"], r["stationID"]): r["label"] for r in recs}
    rep = [v[1] for k, v in f.items() if lab[k] == "replay"]
    hon = [v[1] for k, v in f.items() if lab[k] == "benign"]
    assert rep and hon
    assert all(-1.0 <= v[1] <= 1.0 and 0.0 <= v[0] <= 1.0 for v in f.values())
    assert np.mean(rep) >= np.mean(hon)
