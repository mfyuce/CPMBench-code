"""E9 ayar taramasi: mini-batch birlesimi, varsayilan LP'nin korunmasi, yapilandirma listesi, esik."""
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from gnn_models import LocalTemporalPreservingGNNModel, merge_sequences, train_gnn  # noqa: E402
from e9_tune import DEFAULTS, best_threshold, sample_configs, task_list  # noqa: E402


def _seq(rng, n, T=5, f=6):
    snaps = []
    for t in range(T):
        e = rng.integers(0, n, size=(2, 2 * n))
        e = e[:, e[0] != e[1]]
        d = Data(x=torch.tensor(rng.normal(size=(n, f)), dtype=torch.float),
                 edge_index=torch.tensor(e, dtype=torch.long),
                 edge_attr=torch.tensor(rng.normal(size=(e.shape[1], 4)), dtype=torch.float))
        d.y_w = torch.tensor(rng.integers(0, 2, n), dtype=torch.long)
        d.mask_w = torch.tensor(rng.random(n) < 0.8)
        d.ts = 10 * t
        snaps.append(d)
    return {"snapshots": snaps, "node_labels": torch.zeros(n, dtype=torch.long), "station_ids": list(range(n))}


def test_merge_equals_separate():
    rng = np.random.default_rng(0)
    seqs = [_seq(rng, n) for n in (3, 5, 4)]
    torch.manual_seed(0)
    m = LocalTemporalPreservingGNNModel(in_channels=6, recurrent_dim=8, edge_dim=4, heads=2, gat_layers=2).eval()
    sep = [torch.cat([o for o in [m.forward_all(s["snapshots"])[t] for s in seqs]]) for t in range(5)]
    mer = m.forward_all(merge_sequences(seqs)["snapshots"])
    for a, b in zip(sep, mer):
        assert torch.allclose(a, b, atol=1e-5)


def test_default_lp_unchanged():
    # R1 ana kosusundaki LP (28 ozellik, gizli 16) 4 034 parametreydi
    m = LocalTemporalPreservingGNNModel(in_channels=28, recurrent_dim=16, edge_dim=4)
    assert sum(p.numel() for p in m.parameters()) == 4034
    assert m.net.dropout == 0.5 and len(m.net.gat_extra) == 0


def test_batched_training_runs():
    rng = np.random.default_rng(1)
    seqs = [_seq(rng, 4) for _ in range(6)]
    torch.manual_seed(0)
    m = LocalTemporalPreservingGNNModel(in_channels=6, recurrent_dim=8, edge_dim=4)
    train_gnn(m, seqs, epochs=2, val_sequences=seqs[:2], patience=5, batch_size=4, sched="plateau")


def test_configs_deterministic_default_first():
    for f in ("lp", "lgbm", "xgb"):
        a, b = sample_configs(f), sample_configs(f)
        assert a == b and a[0] == DEFAULTS[f] and len(a) == 24
        assert len({str(c) for c in a}) == 24


def test_task_order_prefix_equal_budget():
    t = task_list(["lp", "lgbm"], 3)
    first = t[:10]                      # deneme 0'in tamami once
    assert {x[2] for x in first} == {0} and len({(x[0], x[1]) for x in first}) == 10


def test_best_threshold():
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([0.1, 0.35, 0.4, 0.8, 0.9])
    thr, f = best_threshold(y, p)
    assert f == 1.0 and 0.35 < thr <= 0.4


def test_nbr_families_share_config_list():
    assert sample_configs("lgbm_nbr") == sample_configs("lgbm")
    assert sample_configs("xgb_nbr") == sample_configs("xgb")


def test_nbr_aggregation_incoming_edges():
    from nbr_features import _agg_seq
    x = torch.tensor([[1.0, 0.0], [3.0, 2.0], [5.0, 4.0]])
    d = Data(x=x, edge_index=torch.tensor([[1, 2, 0], [0, 0, 1]]), edge_attr=torch.ones(3, 4))
    d.y_w = torch.zeros(3, dtype=torch.long); d.mask_w = torch.tensor([True, True, True]); d.ts = 20
    t = _agg_seq({"snapshots": [d], "station_ids": [10, 11, 12], "scenario_id": "s0"}, "p")
    r0 = t[t.station_id == 10].iloc[0]
    assert r0.nb_p_deg == 2 and r0.nb_p_mean0 == 4.0 and r0.nb_p_max1 == 4.0 and r0.window == 2
    r2 = t[t.station_id == 12].iloc[0]
    assert r2.nb_p_deg == 0 and r2.nb_p_mean0 == 0.0 and r2.nb_p_max0 == 0.0
