"""Y13: epoch basi ara kayittan surdurmek kesintisiz egitimle AYNI agirliklari vermeli (EvolveGCN-O, EvolveGCN-H, TGN)."""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
import gnn_models as G                                                # noqa: E402
from torch_geometric.data import Data                                 # noqa: E402


def seqs(n, seed):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        N, snaps, lab = 6, [], (torch.rand(6, generator=g) < .4).long()
        for t in range(1, 9):
            x = torch.randn(N, 28, generator=g) + lab[:, None]
            m = torch.rand(N, generator=g) < .9
            snaps.append(Data(x=x, edge_index=torch.randint(0, N, (2, 10), generator=g), edge_attr=torch.randn(10, 4, generator=g),
                              y_w=lab.clone(), mask_w=m, ts=10 * t))
        out.append({"snapshots": snaps, "node_labels": lab, "num_nodes": N, "station_ids": list(range(N)),
                    "scenario_id": "s", "scenario_attack_type": "sybil"})
    return out


@pytest.mark.parametrize("cls,kw", [("EvolveGCNModel", {"hidden": 8}), ("TGNModel", {"memory_dim": 8, "hidden": 8}),
                                    ("EvolveGCNHImprovedModel", {"num_of_nodes": 6, "recurrent_dim": 8})])
def test_resume_equals_uninterrupted(tmp_path, cls, kw):
    if cls == "EvolveGCNHImprovedModel" and not G._HAS_PYG_TEMPORAL:
        pytest.skip("torch_geometric_temporal yok")
    tr, va = seqs(6, 1), seqs(3, 2)

    def new():
        torch.manual_seed(5)
        return getattr(G, cls)(in_channels=28, **kw)
    fit = lambda m, e, **k: G.train_gnn(m, tr, epochs=e, val_sequences=va, patience=10, **k).state_dict()
    ref = fit(new(), 6)
    c = tmp_path / "a.ckpt"
    fit(new(), 3, ckpt=c)
    torch.manual_seed(999)                                            # yeni surec: RNG farkli, ara kayittan geri yuklenmeli
    out = fit(new(), 6, ckpt=c)
    assert all(torch.equal(ref[k], out[k]) for k in ref)
    with pytest.raises(TimeoutError):
        fit(new(), 6, ckpt=tmp_path / "b.ckpt", stop_at=time.time() - 1)
