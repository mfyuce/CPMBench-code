import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import torch


def test_tgn_vectorized_memory_matches_edge_loop():
    """TGN bellek guncellemesi: toplu (benzersiz kaynak) == eski kenar basina dongu."""
    import gnn_models as g
    torch.manual_seed(0)
    m = g.TGNModel(in_channels=6, memory_dim=8, hidden=8).to(g.DEVICE).eval()
    x = torch.randn(5, 6, device=g.DEVICE)
    mem = torch.randn(5, 8, device=g.DEVICE)
    ei = torch.tensor([[0, 0, 2, 4, 2], [1, 3, 1, 0, 4]], device=g.DEVICE)
    ref = mem.clone()
    for i in range(ei.size(1)):                       # eski uygulama
        s = ei[0, i].item()
        ref[s] = m.memory_updater(x[ei[0, i]].unsqueeze(0), mem[s].unsqueeze(0)).squeeze(0)
    src_u = torch.unique(ei[0])
    new = mem.index_copy(0, src_u, m.memory_updater(x[src_u], mem[src_u]))
    assert torch.allclose(new, ref, atol=1e-6)
