"""
Graph Neural Network modelleri: TGN ve EvolveGCNO.

Graf yapisı (senaryo bazli):
  - Node: CPM ureten her benzersiz arac (stationID)
  - Edge: araç A, araç B'yi algilamis (CPM'de perceived object olarak)
  - Node features: feature_extractor'dan algilama-aggregate ozellikler
  - Temporal: her timestep'te grafin snapshot'u guncellenir
"""

import copy
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from torch_geometric.data import Data
from world_frame import consistency_and_edges
from annotations import core_stations, read_scenario, scenario_id
from torch_geometric.nn import GATConv, GATv2Conv, GCNConv, TopKPooling, TransformerConv
from torch_geometric.utils import add_self_loops, degree as pyg_degree

# Paper's EvolveGCN-H-Improved uses these from torch_geometric_temporal
try:
    from torch_geometric_temporal.nn.recurrent.evolvegcno import (
        glorot, GCNConv_Fixed_W,
    )
    _HAS_PYG_TEMPORAL = True
except ImportError:
    _HAS_PYG_TEMPORAL = False

SNAPSHOT_STRIDE = 10    # Her 10 tick'te bir snapshot al (900/10=90 snapshot)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PROXIMITY_THRESHOLD_M = 100.0   # PHASE F: ground-truth proximity edges <100m
EDGE_FEATURE_DIM = 4            # PHASE G-LP: per-edge attrs (speed/heading/accel/consistency Δ)


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """WGS84 great-circle distance in meters."""
    R = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


# ─── Self-contained EvolveGCN-O ────────────────────────────────────────────────

class EvolveGCNO(nn.Module):
    """
    EvolveGCN-O (Pareja et al., AAAI 2020).
    GRU hidden state = GCN weight matrix.  No torch_geometric_temporal needed.
    Call reset_state() at the start of each new sequence.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        sz = in_channels * out_channels
        self.gru = nn.GRUCell(sz, sz)
        W0 = torch.empty(out_channels, in_channels)
        nn.init.xavier_uniform_(W0)
        self.W0 = nn.Parameter(W0)
        self._h: Optional[torch.Tensor] = None

    def reset_state(self) -> None:
        self._h = None

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # BPTT-correct: use W0 directly (no .detach()) so the initial weight is
        # trainable; carry-forward self._h without .detach() so cross-snapshot
        # gradient flows back through the GRU chain.
        if self._h is None:
            h = self.W0.view(1, -1).to(x.device)
        else:
            h = self._h
        h = self.gru(h, h)          # EvolveGCN-O: weight evolves itself
        self._h = h
        W = h.view(self.in_channels, self.out_channels)   # (in, out)

        N = x.size(0)
        if edge_index.size(1) > 0:
            ei, _ = add_self_loops(edge_index, num_nodes=N)
        else:
            idx = torch.arange(N, device=x.device)
            ei = torch.stack([idx, idx], dim=0)

        row, col = ei
        deg = pyg_degree(col, N, dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0.0
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        support = x @ W  # (N, out)
        out = torch.zeros(N, self.out_channels, device=x.device, dtype=x.dtype)
        out.scatter_add_(0,
                         col.unsqueeze(-1).expand(-1, self.out_channels),
                         norm.unsqueeze(-1) * support[row])
        return out


# ─── Veri hazırlama ────────────────────────────────────────────────────────────

# E10 : GNN girdi ayarlari. Onbellek anahtarina girer (train_eval._gnn_cache_path -> gnn_cfg_tag).
#   window: "tick" = anlik goruntu yalniz ts tikinin mesajlarindan (eski davranis; pencerenin 10 tikinden 1'i);
#           "all"  = pencerenin (ts-STRIDE, ts] tum tikleri: dugum ozelligi tik ozelliklerinin ortalamasi (tablosal birimle ayni
#                    bilgi), kenarlar tikler uzerinden birlesim, "expected" kenar ozniteligi tikler uzerinden ortalama.
GNN_CFG = {"window": "tick"}
GNN_SEQ_VERSION = "e10a"
EXPECT_EDGE_DIM = 8   # edge_mode="expected": [goruldu, poz artigi, teyit edilen nesne, curutulen nesne] + eski 4


def set_gnn_window(mode: str):
    if mode not in ("tick", "all"):
        raise ValueError(f"gnn window: {mode!r}")
    GNN_CFG["window"] = mode


def gnn_cfg_tag() -> str:
    return f"{GNN_SEQ_VERSION}|w={GNN_CFG['window']}|stride={SNAPSHOT_STRIDE}"


def edge_dim_for(edge_mode: str) -> int:
    return EXPECT_EDGE_DIM if edge_mode == "expected" else EDGE_FEATURE_DIM


def _node_feat(r: dict, cons: dict, plaus: Optional[dict]) -> np.ndarray:
    vd = r["stationDataContainer"]["vehicleData"]
    objs = r["perceivedObjects"]
    n = len(objs)
    dists = [np.sqrt(o["xDistance"] ** 2 + o["yDistance"] ** 2) for o in objs]
    speeds = [np.sqrt(o["xSpeed"] ** 2 + o["ySpeed"] ** 2) for o in objs]
    confs = [o["detectionConfidence"] for o in objs]
    mean_agree, min_agree, pos_var = cons.get(r["stationID"], (1.0, 1.0, 0.0))
    feat = np.array([
        vd["speed"],
        np.sin(np.radians(vd["heading"])),
        np.cos(np.radians(vd["heading"])),
        vd["acceleration"],
        vd["length"],
        float(n),
        float(np.mean(dists)) if dists else 0.0,
        float(np.std(dists)) if dists else 0.0,
        float(np.max(dists)) if dists else 0.0,
        float(np.min(dists)) if dists else 0.0,
        float(np.mean(speeds)) if speeds else 0.0,
        float(np.std(speeds)) if speeds else 0.0,
        float(np.max(speeds)) if speeds else 0.0,
        float(np.mean(confs)) if confs else 0.0,
        float(np.min(confs)) if confs else 0.0,
        float(sum(1 for o in objs if o["objectClassification"] == "vehicle") / max(n, 1)),
        float(sum(1 for o in objs if o["objectClassification"] == "unknown") / max(n, 1)),
        mean_agree,
        min_agree,
        pos_var,
    ], dtype=np.float32)
    if plaus is not None:
        from plausibility import PLAUS_COLS
        feat = np.concatenate([feat, np.asarray(plaus.get((r["timestep"], r["stationID"]), [0.0] * len(PLAUS_COLS)),
                                                dtype=np.float32)])
    return feat


def _expected_edges(view, pairs, gate_m: float, range_m: float) -> Dict[Tuple[int, int], List[float]]:
    """Beklenen-gorus kenarlari (E10.3, denetim raporu (f)): bildirilen kendi konumlari <= range_m olan her cift, iki yon.
    Kenar varligi eslesme sonucuna BAGLI DEGIL (algi grafinda saldiri kendi kanit kenarini siliyordu). S->D ozniteligi
    (D'ye S'den giden mesaj, D hakkinda S'nin kaniti):
      goruldu   S'nin bir nesnesi D'nin bildirdigi poza kapidan geciyor (0/1)
      artik     S'nin nesnelerinden D'nin pozuna en kucuk dp (m; nesne yoksa range_m, ust sinir range_m)
      teyit     D'nin nesnelerinden S'ninkilerle eslesenlerin sayisi
                D yol kenari birimiyse goruldu=1, artik=0: kimse onu nesne olarak bildirmez, yoklugu supheli degildir
      curutulen D'nin, S'nin gormesi beklenen (`view.sees`, S'nin kendisi degil) ama S'nin eslesmeyen nesne sayisi
    """
    from matching import _cost
    out = {}
    sts = view.stations
    matched = {}
    for (A, B), ms in pairs.items():
        matched[(A, B)] = {i for i, _, _ in ms}       # A'nin B ile eslesen nesneleri
        matched[(B, A)] = {j for _, j, _ in ms}
    for S in sts:
        ps = view.self_pv[S]
        for D in sts:
            if D == S:
                continue
            pd_ = view.self_pv[D]
            if np.hypot(ps[0] - pd_[0], ps[1] - pd_[1]) > range_m:
                continue
            os_ = view.objs[S]
            if D in view.rsu:
                seen, resid = 1.0, 0.0
            elif len(os_):
                C, DP = _cost(os_, pd_[None, :])
                seen = float(C.min() <= gate_m)
                resid = float(min(DP.min(), range_m))
            else:
                seen, resid = 0.0, range_m
            od = view.objs[D]
            conf = matched.get((D, S), set())
            ref = 0
            sees = view.sees(S, od[:, :2], view.body[D])
            for i, o in enumerate(od):
                d = np.hypot(o[0] - ps[0], o[1] - ps[1])
                if gate_m < d and sees[i] and i not in conf:
                    ref += 1
            out[(S, D)] = [seen, resid, float(len(conf)), float(ref)]
    return out


def build_scenario_graph_sequence(
    scenario_file: Path,
    feature_cols: List[str],
    edge_mode: str = "perception",
    proximity_threshold_m: float = PROXIMITY_THRESHOLD_M,
    visible=None,
    receiver=None,
) -> Optional[Dict]:
    """
    Tek senaryo JSONL dosyasindan temporal graf dizisi olusturur.

    Alici merkezli gorunum (E9 takip; `rx_graph.py`): `visible` kayitlarla hizali bool listesi (alicinin aldigi mesajlar).
    Verilirse dugum ozellikleri, tutarlilik, kenarlar ve pencere maskesi yalniz gorunen kayitlardan kurulur; dugum kumesi ve
    etiketler degismez. `receiver` istasyonu (alicinin kendisi) tahmin birimi olmaz.

    edge_mode:
      - "perception"     : sadece CPM perceivedObjects edges (A→B if A perceives B) — mevcut default
      - "proximity"      : CPM ∪ ground-truth proximity edges (<proximity_threshold_m, bidirectional)
      - "proximity_only" : sadece ground-truth proximity edges (CPM yok) — BurST-ADMA-class density
      - "expected"       : E10.3 beklenen-gorus grafi (bildirilen konumlar <= proximity_threshold_m, iki yon; eslesme sonucu
                           kenar ozniteliginde, `_expected_edges`); yalniz deployable eslestirme
    Proximity edges, her stationID'nin kendi `managementContainer.referencePosition`'undan
    (CPM gönderirken kendi GPS'i — ground truth değil ama sahip aracın kendi konumu, occlusion-bağımsız)
    haversine ile hesaplanır.

    Pencere: `GNN_CFG["window"]` ("tick" eski davranis, "all" pencerenin tum tikleri; bkz. GNN_CFG).

    Returns: {"snapshots": [Data, ...], "node_labels": Tensor, "station_ids": list}
    None donerse dosya okunamadi/yetersiz veri.
    """
    if edge_mode not in {"perception", "proximity", "proximity_only", "expected"}:
        raise ValueError(f"edge_mode must be one of perception/proximity/proximity_only/expected, got {edge_mode!r}")
    records: List[dict] = read_scenario(scenario_file)   # v3: annotation birlestirilir

    if not records:
        return None

    # station_id → local node index
    stations = sorted({r["stationID"] for r in records})
    st_idx = {s: i for i, s in enumerate(stations)}
    N = len(stations)

    # Node label: her aracin CPM'lerindeki hakim label (majority)
    # Bir arac ya surekli benign ya surekli saldirgan
    label_vote: Dict[int, List[int]] = defaultdict(list)
    for r in records:
        label_vote[r["stationID"]].append(0 if r["label"] == "benign" else 1)
    node_labels = torch.tensor(
        [round(np.mean(label_vote[s])) for s in stations], dtype=torch.long
    )

    # Scenario-level attack type: bir senaryoda tek saldirı türü olur
    # (cp_scenario_gen.py: attack_type rng.choice(ATTACK_TYPES) per scenario).
    non_benign = [r["label"] for r in records if r["label"] != "benign"]
    scenario_attack_type = (
        max(set(non_benign), key=non_benign.count) if non_benign else None
    )
    max_ts = max(r["timestep"] for r in records)          # tum kayitlardan: alici gorunumleri ayni uzunlukta
    if visible is not None:
        records = [r for r, v in zip(records, visible) if v]

    # Timestep'lere gore grupla
    ts_groups: Dict[int, List[dict]] = defaultdict(list)
    for r in records:
        ts_groups[r["timestep"]].append(r)

    # E3: son kismi pencere (ornegin 891..899) de anlik goruntu alsin -> tablosal birimlerle ayni kume
    snapshot_ts = list(range(0, max_ts + SNAPSHOT_STRIDE, SNAPSHOT_STRIDE))

    # 20 feature: 5 ego + 1 obj_count + 4 dist + 3 speed + 2 conf + 2 type + 3 consistency
    # Consistency: aynı timestep'te aynı groundTruthID'yi bildiren diğer araçlarla
    #   pozisyon farkı. Ghost vehicle → diğer araç görmüyor → agreement=0.
    from world_frame import MATCHING
    plaus = None
    n_plaus = 0
    if MATCHING["features"] == "plaus":
        from plausibility import plausibility_for_records, PLAUS_COLS
        plaus = plausibility_for_records(records)
        n_plaus = len(PLAUS_COLS)
    NODE_FEATURE_DIM = 20 + n_plaus
    node_feat_cache: Dict[int, np.ndarray] = {
        s: np.zeros(NODE_FEATURE_DIM, dtype=np.float32) for s in stations
    }
    if edge_mode == "expected":
        if MATCHING["mode"] != "deployable":
            raise ValueError("edge_mode='expected' yalniz deployable eslestirmeyle")
        from matching import TimestepView, match_pairs, consistency_from_view
    window_all = GNN_CFG["window"] == "all"
    core = core_stations(scenario_file)                      # None: butun istasyonlar birim (R1 verisi)
    off = [] if core is None else [i for s, i in st_idx.items() if s not in core]

    snapshots: List[Data] = []

    for ts in snapshot_ts:
        ticks = range(max(0, ts - SNAPSHOT_STRIDE + 1), ts + 1) if window_all else (ts,)
        feats: Dict[int, List[np.ndarray]] = defaultdict(list)
        edge_pairs: set = set()  # set of (src_idx, dst_idx) avoids duplicates
        exp_attr: Dict[Tuple[int, int], List[List[float]]] = defaultdict(list)
        for t in ticks:
            recs_t = ts_groups.get(t, [])
            if not recs_t:
                continue
            # Tutarlilik: ortak dunya cercevesinde (world_frame, feature_extractor ile ayni kod)
            if edge_mode == "expected":
                g = MATCHING["gate_m"]
                view = TimestepView(recs_t)
                pairs = match_pairs(view, g)
                consistency, perc_edges = consistency_from_view(view, g, pairs), []
                for (a_, b_), v in _expected_edges(view, pairs, g, proximity_threshold_m).items():
                    if a_ in st_idx and b_ in st_idx:
                        exp_attr[(st_idx[a_], st_idx[b_])].append(v)
            else:
                consistency, perc_edges = consistency_and_edges(recs_t)
            for r in recs_t:
                feats[r["stationID"]].append(_node_feat(r, consistency, plaus))

            # Edge construction — three modes (PHASE F):
            #   perception     : CPM perceived → directed A→B
            #   proximity      : CPM ∪ proximity (<threshold) → bidirectional
            #   proximity_only : sadece proximity → bidirectional
            if edge_mode in ("perception", "proximity"):
                # Algi kenarlari: deployable = A'nin nesnesi B'nin kendi pozuna kapidan geciyor; oracle = groundTruthID
                for src_st, dst_st in perc_edges:
                    if src_st in st_idx and dst_st in st_idx:
                        edge_pairs.add((st_idx[src_st], st_idx[dst_st]))

            if edge_mode in ("proximity", "proximity_only"):
                # Bu ts'te kendi konumunu CPM ile bildiren araçları topla
                pos_map: Dict[int, Tuple[float, float]] = {}
                for r in recs_t:
                    st = r["stationID"]
                    if st not in st_idx:
                        continue
                    rp = r.get("managementContainer", {}).get("referencePosition")
                    if rp is None:
                        continue
                    pos_map[st] = (rp["latitude"], rp["longitude"])
                # Pairwise proximity — bidirectional edges
                sts = list(pos_map.keys())
                for i, sa in enumerate(sts):
                    la, lo = pos_map[sa]
                    for sb in sts[i + 1:]:
                        lb, lo_b = pos_map[sb]
                        if _haversine_m(la, lo, lb, lo_b) <= proximity_threshold_m:
                            edge_pairs.add((st_idx[sa], st_idx[sb]))
                            edge_pairs.add((st_idx[sb], st_idx[sa]))
        if edge_mode == "expected":
            edge_pairs = set(exp_attr)

        for st, fs in feats.items():
            if st in st_idx:
                node_feat_cache[st] = fs[0] if len(fs) == 1 else np.mean(fs, axis=0).astype(np.float32)

        # Node feature matrisi
        x = torch.tensor(
            np.stack([node_feat_cache[s] for s in stations]), dtype=torch.float
        )

        if edge_pairs:
            pl = sorted(edge_pairs)
            src_list = [s for s, _ in pl]
            dst_list = [d for _, d in pl]
            edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
            # Per-edge attributes for edge-attention GNNs (PHASE G-LP / local_preserving).
            # Neighbour-disagreement deltas from the RAW node features at the edge
            # endpoints (computed here, before z-score) — mirrors the EvolveGCNOi_CPM
            # `compute_relational` edge features adapted to CPMBench's 20-dim layout:
            #   col0=speed, col1=sin(head), col2=cos(head), col3=accel, col17=mean_agree.
            # Heading delta = chord distance between unit heading vectors (sin,cos).
            xs, xd = x[edge_index[0]], x[edge_index[1]]
            edge_attr = torch.stack([
                (xs[:, 0] - xd[:, 0]).abs(),                                  # speed Δ
                torch.sqrt((xs[:, 1] - xd[:, 1]) ** 2
                           + (xs[:, 2] - xd[:, 2]) ** 2),                     # heading Δ (chord)
                (xs[:, 3] - xd[:, 3]).abs(),                                  # accel Δ
                (xs[:, 17] - xd[:, 17]).abs(),                                # consistency Δ
            ], dim=1)
            if edge_mode == "expected":
                ex = torch.tensor(np.array([np.mean(exp_attr[e], axis=0) for e in pl]), dtype=torch.float)
                edge_attr = torch.cat([ex, edge_attr], dim=1)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, edge_dim_for(edge_mode)), dtype=torch.float)

        # E3 pencere birimi: (istasyon, ticks (ts-10, ts]); etiket = pencerede saldiri etiketli mesaj var mi;
        # maske = pencerede mesaj var mi (sessiz istasyon tahmin edilmez).
        y_w = torch.zeros(N, dtype=torch.long)
        m_w = torch.zeros(N, dtype=torch.bool)
        for t in range(max(0, ts - SNAPSHOT_STRIDE + 1), ts + 1):
            for r in ts_groups.get(t, []):
                i = st_idx[r["stationID"]]
                m_w[i] = True
                if r["label"] != "benign":
                    y_w[i] = 1
        if receiver is not None and receiver in st_idx:
            m_w[st_idx[receiver]] = False
        m_w[off] = False
        snapshots.append(Data(x=x, edge_index=edge_index,
                              edge_attr=edge_attr, y=node_labels, y_w=y_w, mask_w=m_w, ts=ts))

    if len(snapshots) < 2:
        return None

    return {
        "snapshots": snapshots,
        "node_labels": node_labels,
        "station_ids": stations,
        "num_nodes": N,
        "scenario_attack_type": scenario_attack_type,
        "scenario_id": scenario_id(scenario_file),
        "receiver": receiver,
    }


# ─── EvolveGCN-H-Improved (PIMRC 2025 paper modeli) ────────────────────────────
# Port from github.com/mfyuce/EvolveGCNOi_CPM
#   graphs/recurrent/evolvegcnh_improved.py + graphs_evolvegcn_h_improved.py
# Adaptasyonlar:
#  - Variable node count: pooling sonrası pad/truncate ile in_channels'a sabitle
#  - Final layer: Linear(2,1) → Linear(2, num_classes) for class-weighted CE
#  - Eski API uyumu: forward(snapshots: List[Data]) → final node logits

class EvolveGCNHImproved(nn.Module):
    """Paper'ın core recurrent katmanı: TopKPooling + GRU + GCNConv_Fixed_W."""

    def __init__(self, num_of_nodes: int, in_channels: int,
                 improved: bool = False, cached: bool = False,
                 normalize: bool = True, add_self_loops: bool = True):
        super().__init__()
        if not _HAS_PYG_TEMPORAL:
            raise ImportError(
                "torch_geometric_temporal required for EvolveGCNHImproved. "
                "Install: pip install torch-geometric-temporal"
            )
        self.num_of_nodes = num_of_nodes
        self.in_channels = in_channels
        self.weight = None
        self.initial_weight = nn.Parameter(torch.Tensor(in_channels, in_channels))

        # ratio sabit 0.5 — recurrent_dim'den bağımsız; num_of_nodes küçük
        # senaryolarda ratio=in_channels/num_of_nodes > 1 olunca TopKPooling
        # degenereydi (tüm node'ları tutuyordu, padding pollution).
        self.ratio = 0.5
        self.pooling_layer = TopKPooling(in_channels, self.ratio)
        self.recurrent_layer = nn.GRU(
            input_size=in_channels, hidden_size=in_channels, num_layers=1
        )
        self.conv_layer = GCNConv_Fixed_W(
            in_channels=in_channels, out_channels=in_channels,
            improved=improved, cached=cached,
            normalize=normalize, add_self_loops=add_self_loops,
        )
        self.reset_parameters()

    def reset_parameters(self):
        glorot(self.initial_weight)

    def reset_state(self):
        self.weight = None

    def forward(self, X: torch.Tensor, edge_index: torch.Tensor,
                edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Pool to reduce node count; paper assumes ratio*N == in_channels.
        # Variable N → pad/truncate to in_channels for GRU shape compatibility.
        X_tilde, _, _, _, _, _ = self.pooling_layer(X, edge_index)
        n = X_tilde.size(0)
        if n < self.in_channels:
            pad = torch.zeros(self.in_channels - n, self.in_channels, device=X.device)
            X_tilde = torch.cat([X_tilde, pad], dim=0)
        elif n > self.in_channels:
            X_tilde = X_tilde[:self.in_channels]
        # X_tilde shape: (in_channels, in_channels) → (seq_len=1, batch=in_channels, in_channels)
        X_tilde = X_tilde[None, :, :]

        # BPTT-correct state handling:
        # - First snapshot: use the trainable initial_weight (NOT .data).
        # - Subsequent snapshots: carry the evolved weight forward, retaining
        #   autograd so cross-snapshot gradients flow through the GRU chain.
        # The reset_state() call at the start of each scenario re-establishes
        # the initial_weight for the new sequence.
        if self.weight is None:
            W = self.initial_weight[None, :, :]  # (1, in_channels, in_channels)
        else:
            W = self.weight[None, :, :]
        X_tilde, W = self.recurrent_layer(X_tilde, W)
        self.weight = W.squeeze(dim=0)  # keep autograd: BPTT works across snaps

        # Apply evolved W to original full-size X via GCNConv_Fixed_W
        return self.conv_layer(W.squeeze(dim=0), X, edge_index, edge_weight)


class EvolveGCNHImprovedModel(nn.Module):
    """
    PIMRC paper'ın RecurrentGCN1: input proj → recurrent → 3× GCNConv → Linear.
    v2 değişiklikleri (kapasite artışı):
      - recurrent_dim: 4 → 16  (20→16 projection, GRU 16×16)
      - TopKPooling ratio sabit 0.5 (recurrent_dim'den bağımsız)
      - GCNConv kanallar: 16→32→16→4, linear: 4→2
    """

    def __init__(self, in_channels: int, num_of_nodes: int,
                 recurrent_dim: int = 16, num_classes: int = 2):
        super().__init__()
        self.proj = nn.Linear(in_channels, recurrent_dim)
        self.recurrent = EvolveGCNHImproved(num_of_nodes, recurrent_dim)
        self.conv1 = GCNConv(recurrent_dim, 32)
        self.conv2 = GCNConv(32, 16)
        self.conv3 = GCNConv(16, 4)
        self.linear = nn.Linear(4, num_classes)

    def _step(self, snap: Data) -> torch.Tensor:
        x = self.proj(snap.x.to(DEVICE))
        ei = snap.edge_index.to(DEVICE)
        h = self.recurrent(x, ei).tanh()
        h = self.conv1(h, ei).tanh()
        h = self.conv2(h, ei).tanh()
        h = F.dropout(h, p=0.5, training=self.training)
        h = self.conv3(h, ei)
        return self.linear(h)

    def forward(self, snapshots: List[Data]) -> torch.Tensor:
        """Inference: son snapshot logits (tam sekans görüldükten sonra)."""
        self.recurrent.reset_state()
        h = None
        for snap in snapshots:
            h = self._step(snap)
        return h

    def forward_all(self, snapshots: List[Data]) -> List[torch.Tensor]:
        """Training: her snapshot için logit döndürür — per-snapshot loss için."""
        self.recurrent.reset_state()
        return [self._step(snap) for snap in snapshots]


class EvolveGCNHWideResidModel(nn.Module):
    """Enhanced EvolveGCN-H — port of `EvolveHWideResid` (registry `evolve_h_best`,
    "strongest pure-EvolveGCN-H") from the EvolveGCNOi_CPM re-eval track.

    Two enhancements over EvolveGCNHImprovedModel:
      (1) WIDE: project in_channels -> recurrent_dim (=proj) BEFORE the recurrent
          layer, widening the TopK->GRU temporal summary (more nodes kept).
      (2) RESIDUAL head: two GCNConv layers with skip connections (h_{i+1}=conv+h_i)
          instead of the plain 3-conv tanh stack — fights over-smoothing.

    Same snapshot interface as EvolveGCNHImprovedModel (forward / forward_all /
    reset_state) and REUSES the BPTT-correct EvolveGCNHImproved recurrent layer,
    so cross-snapshot gradients flow (no .data/.detach()).

    Sparse-graph caveat: `recurrent_dim` (=proj) sets the TopK->GRU width. On
    CARLA's ~8-node graphs TopK keeps ~4 rows that are zero-padded to proj, so a
    large proj adds padding pollution. proj in [20, 32] is the useful range; sweep
    via --recurrent-dim (32 = full WideResid as designed; 20 ≈ residual-only).
    """

    def __init__(self, in_channels: int, num_of_nodes: int,
                 recurrent_dim: int = 32, hidden: int = 32, num_classes: int = 2):
        super().__init__()
        self.pre = nn.Linear(in_channels, recurrent_dim)
        self.recurrent = EvolveGCNHImproved(num_of_nodes, recurrent_dim)
        self.proj2 = nn.Linear(recurrent_dim, hidden)
        self.conv1 = GCNConv(hidden, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.linear = nn.Linear(hidden, num_classes)

    def _step(self, snap: Data) -> torch.Tensor:
        x = F.relu(self.pre(snap.x.to(DEVICE)))
        ei = snap.edge_index.to(DEVICE)
        hh = self.recurrent(x, ei)              # (N, recurrent_dim), evolves weight
        h0 = F.relu(self.proj2(hh))             # (N, hidden)
        h1 = F.relu(self.conv1(h0, ei)) + h0    # residual
        h1 = F.dropout(h1, p=0.5, training=self.training)
        h2 = F.relu(self.conv2(h1, ei)) + h1    # residual
        return self.linear(h2)

    def forward(self, snapshots: List[Data]) -> torch.Tensor:
        """Inference: son snapshot logits (tam sekans görüldükten sonra)."""
        self.recurrent.reset_state()
        h = None
        for snap in snapshots:
            h = self._step(snap)
        return h

    def forward_all(self, snapshots: List[Data]) -> List[torch.Tensor]:
        """Training: her snapshot için logit döndürür — per-snapshot loss için."""
        self.recurrent.reset_state()
        return [self._step(snap) for snap in snapshots]


# ─── Local-Temporal-Preserving GNN (PHASE G-LP) ─────────────────────────────────

class LocalTemporalPreservingGNN(nn.Module):
    """Per-node GRUCell (purely local temporal dynamics — NO graph-convolutional
    smoothing) + GATv2 edge-attention over neighbour disagreements, CONCATENATED
    so a node's own anomaly signal is never averaged away by message passing.

    Port of `LocalTemporalPreservingGNN` from the EvolveGCNOi_CPM re-eval track
    (the first GNN there to beat RF on BurST-ADMA CPM). The concat (vs averaging)
    is the mechanism: standard graph-convolutional recurrence smooths away the
    local anomaly signal that RF exploits; here the local GRU state H_new is kept
    alongside the edge-attended neighbour context g.

    forward(x, edge_index, edge_attr, H) -> (logits, H_new); H carries the
    per-node hidden state across snapshots (full BPTT — no .data/.detach()).
    """

    # E5 ablasyon varyantlari: full | gru_only | gat_only | mean | no_edge_attr | no_edges
    VARIANTS = ("full", "gru_only", "gat_only", "mean", "no_edge_attr", "no_edges")

    CONVS = ("gatv2", "transformer")

    def __init__(self, in_f: int, edge_dim: int, hidden: int = 32,
                 dropout: float = 0.5, variant: str = "full", heads: int = 2, gat_layers: int = 1,
                 conv: str = "gatv2"):
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError(f"variant {variant!r}")
        if conv not in self.CONVS:
            raise ValueError(f"conv {conv!r}")
        self.variant = variant
        if variant == "gat_only":
            self.local_gru = None
            self.enc = nn.Linear(in_f, hidden)        # yinelemesiz yerel kodlayici
        else:
            self.local_gru = nn.GRUCell(in_f, hidden)
        self.hidden = hidden
        if variant != "gru_only":
            # E9: baş sayısı ve katman ayarlanabilir; varsayılan (2 baş, 1 katman) eski model
            ed = None if variant == "no_edge_attr" else edge_dim
            if conv == "gatv2":
                # edge_attr yalniz dikkat logitine girer (tek komsuda etkisiz; denetim raporu madde 7)
                mk = lambda: GATv2Conv(hidden, hidden, heads=heads, concat=False, edge_dim=ed, add_self_loops=False)
            else:
                # E10.3: TransformerConv'da edge_attr hem dikkate hem MESAJA (value + W_e e_ij) girer; kok agirligi yok
                # (dugumun kendi durumu zaten H_new ile birlestiriliyor), komsusuz dugumde g = 0
                mk = lambda: TransformerConv(hidden, hidden, heads=heads, concat=False, edge_dim=ed, root_weight=False)
            self.gat = mk()
            self.gat_extra = nn.ModuleList([mk() for _ in range(gat_layers - 1)])
        self.lin1 = nn.Linear(hidden * (1 if variant in ("gru_only", "mean") else 2), hidden)
        self.classifier = nn.Linear(hidden, 2)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor = None,
                H: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        v = self.variant
        if H is None:
            H = torch.zeros(x.size(0), self.hidden, device=x.device)
        H_new = F.elu(self.enc(x)) if v == "gat_only" else self.local_gru(x, H)
        if v == "gru_only":
            h = F.relu(self.lin1(H_new))
        else:
            if v == "no_edges":
                edge_index = edge_index[:, :0]
                edge_attr = None if edge_attr is None else edge_attr[:0]
            ea = None if v == "no_edge_attr" else edge_attr
            g = F.elu(self.gat(H_new, edge_index, edge_attr=ea))
            for conv in self.gat_extra:
                g = F.elu(conv(g, edge_index, edge_attr=ea))
            h = F.relu(self.lin1((H_new + g) / 2 if v == "mean" else torch.cat([H_new, g], dim=-1)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.classifier(h), H_new


class LocalTemporalPreservingGNNModel(nn.Module):
    """Snapshot-sequence wrapper around LocalTemporalPreservingGNN matching the
    CPMBench GNN interface (forward / forward_all). Threads the per-node GRU hidden
    state H across snapshots; reads per-edge features from `snap.edge_attr`.

    `recurrent_dim` sets the GRU/GAT hidden width (default 32, as in the source).
    `num_of_nodes` is accepted for dispatch symmetry with the EvolveGCN-H models
    but unused — this architecture is node-count agnostic (per-node GRUCell).
    """

    def __init__(self, in_channels: int, num_of_nodes: int = None,
                 recurrent_dim: int = 32, edge_dim: int = EDGE_FEATURE_DIM,
                 num_classes: int = 2, variant: str = "full",
                 dropout: float = 0.5, heads: int = 2, gat_layers: int = 1, conv: str = "gatv2"):
        super().__init__()
        self.edge_dim = edge_dim
        self.net = LocalTemporalPreservingGNN(in_channels, edge_dim=edge_dim,
                                              hidden=recurrent_dim, variant=variant,
                                              dropout=dropout, heads=heads, gat_layers=gat_layers, conv=conv)
        if num_classes != 2:
            self.net.classifier = nn.Linear(recurrent_dim, num_classes)

    def reset_state(self) -> None:
        """No-op — recurrence resets via H=None at the start of each sequence."""

    def _edge_attr(self, snap: Data, num_edges: int) -> torch.Tensor:
        ea = getattr(snap, "edge_attr", None)
        if ea is None:                              # robustness vs pre-edge_attr caches
            ea = torch.zeros((num_edges, self.edge_dim), dtype=torch.float)
        return ea.to(DEVICE)

    def forward_all(self, snapshots: List[Data]) -> List[torch.Tensor]:
        """Training: per-snapshot logits (per_snap loss)."""
        H, out = None, []
        for snap in snapshots:
            x = snap.x.to(DEVICE)
            ei = snap.edge_index.to(DEVICE)
            logits, H = self.net(x, ei, self._edge_attr(snap, ei.size(1)), H)
            out.append(logits)
        return out

    def forward(self, snapshots: List[Data]) -> torch.Tensor:
        """Inference: last-snapshot logits (after the full sequence is seen)."""
        H, logits = None, None
        for snap in snapshots:
            x = snap.x.to(DEVICE)
            ei = snap.edge_index.to(DEVICE)
            logits, H = self.net(x, ei, self._edge_attr(snap, ei.size(1)), H)
        return logits


# ─── EvolveGCN modeli ──────────────────────────────────────────────────────────

class EvolveGCNModel(nn.Module):
    """
    EvolveGCNO: GRU tabanli evrilen GCN agirliklari.
    Temporal snapshot dizisini isler, son snapshot'ta node siniflandirmasi yapar.
    """

    def __init__(self, in_channels: int, hidden: int = 64, num_classes: int = 2):
        super().__init__()
        self.conv1 = EvolveGCNO(in_channels, hidden)
        self.conv2 = EvolveGCNO(hidden, hidden)
        self.clf = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden // 2, num_classes),
        )

    def forward_all(self, snapshots: List[Data]) -> List[torch.Tensor]:
        """E3: her anlik goruntude dugum logitleri (pencere birimi)."""
        self.conv1.reset_state()
        self.conv2.reset_state()
        out = []
        for snap in snapshots:
            x = snap.x.to(DEVICE)       # actual node features at this timestep
            ei = snap.edge_index.to(DEVICE)
            h = F.relu(self.conv1(x, ei))   # weights evolve, features come from snap
            h = F.relu(self.conv2(h, ei))
            out.append(self.clf(h))
        return out

    def forward(self, snapshots: List[Data]) -> torch.Tensor:
        return self.forward_all(snapshots)[-1]


# ─── TGN modeli ────────────────────────────────────────────────────────────────

class TGNModel(nn.Module):
    """
    Basitleştirilmiş TGN (Temporal Graph Network):
    - GRU tabanlı node memory
    - Her temporal event'te memory guncelleme
    - Snapshot bazli GAT aggregation
    - Final node classification

    Tam TGN (Rossi et al. 2020) yerine, core prensipler korunarak
    PyG data pipeline ile uyumlu implementasyon.
    """

    def __init__(self, in_channels: int, memory_dim: int = 64,
                 hidden: int = 64, num_classes: int = 2):
        super().__init__()
        self.memory_dim = memory_dim
        self.in_channels = in_channels

        # Memory module: edge event'i islediginde node memory'sini guncelle
        self.memory_updater = nn.GRUCell(in_channels, memory_dim)
        # Aggregation: memory + node features → GAT
        self.gat = GATConv(memory_dim + in_channels, hidden, heads=2, concat=False)
        self.clf = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden // 2, num_classes),
        )

    def _reset_memory(self, num_nodes: int) -> torch.Tensor:
        return torch.zeros(num_nodes, self.memory_dim, device=DEVICE)

    def forward(self, snapshots: List[Data]) -> torch.Tensor:
        return self.forward_all(snapshots)[-1]

    def forward_all(self, snapshots: List[Data]) -> List[torch.Tensor]:
        """E3: her anlik goruntude dugum logitleri (pencere birimi)."""
        N = snapshots[0].x.size(0)
        memory = self._reset_memory(N)
        outs = []

        for snap in snapshots:
            x = snap.x.to(DEVICE)
            ei = snap.edge_index.to(DEVICE)

            # Temporal event: her edge (src→dst) memory'yi gunceller
            if ei.size(1) > 0:
                # Kenar basina dongunun birebir esdegeri: ayni kaynagin tum kenarlarinda girdi x[s] ve
                # eski memory[s] ayni -> benzersiz kaynaklar icin tek toplu GRUCell (perf; sonuc ayni).
                src_u = torch.unique(ei[0])
                upd = self.memory_updater(x[src_u], memory[src_u])
                memory = memory.index_copy(0, src_u, upd)

            # Aggregation: memory || node_features → GAT
            h = torch.cat([memory, x], dim=-1)
            h = F.relu(self.gat(h, ei if ei.size(1) > 0 else
                                torch.zeros((2, 0), dtype=torch.long, device=DEVICE)))
            outs.append(self.clf(h))

        return outs


# ─── Eğitim/değerlendirme yardımcıları ────────────────────────────────────────

def _compute_class_weights(graph_sequences: List[Dict], unit: str = "window") -> torch.Tensor:
    """
    Node-level class imbalance'a karsi inverse-frequency agirligi.
    Cogu senaryoda 1-2 saldirgan arac × 20+ benign → naive cross-entropy
    her seye 0 der, F1=0 cikar. Bu duzeltme pozitif sinifa ag verir.
    """
    counts = torch.zeros(2)
    for seq in graph_sequences:
        if unit == "window":
            for snap in seq["snapshots"]:
                lab = snap.y_w[snap.mask_w]
                counts[0] += (lab == 0).sum().item()
                counts[1] += (lab == 1).sum().item()
            continue
        labels = seq["node_labels"]
        counts[0] += (labels == 0).sum().item()
        counts[1] += (labels == 1).sum().item()
    total = counts.sum()
    weights = total / (2.0 * counts.clamp(min=1.0))
    return weights.to(DEVICE)


def _per_snap_loss(model: nn.Module, snaps, labels, loss_fn: str,
                   class_weights: Optional[torch.Tensor]) -> torch.Tensor:
    """Per-snapshot CE (or MSE) averaged over T snapshots."""
    all_logits = model.forward_all(snaps)
    if loss_fn == "ce":
        ce_per_snap = [
            F.cross_entropy(logits, labels, weight=class_weights)
            for logits in all_logits
        ]
        return sum(ce_per_snap) / len(all_logits)
    elif loss_fn == "mse":
        # Convert labels to one-hot for MSE on logits (PIMRC original style)
        n_cls = all_logits[0].size(-1)
        y_oh = F.one_hot(labels, num_classes=n_cls).float()
        mse_per_snap = [torch.mean((logits - y_oh) ** 2) for logits in all_logits]
        return sum(mse_per_snap) / len(all_logits)
    else:
        raise ValueError(f"loss_fn must be ce|mse, got {loss_fn!r}")


def _window_loss(model: nn.Module, snaps, loss_fn: str,
                 class_weights: Optional[torch.Tensor]) -> torch.Tensor:
    """E3: her anlik goruntude yalniz mesaj gonderen dugumler (maske), pencere etiketi; T-ortalamasi."""
    all_logits = model.forward_all(snaps)
    losses = []
    for logits, snap in zip(all_logits, snaps):
        m = snap.mask_w.to(DEVICE)
        if not bool(m.any()):
            continue
        y = snap.y_w.to(DEVICE)[m]
        if loss_fn == "ce":
            losses.append(F.cross_entropy(logits[m], y, weight=class_weights))
        else:
            y_oh = F.one_hot(y, num_classes=logits.size(-1)).float()
            losses.append(torch.mean((logits[m] - y_oh) ** 2))
    return sum(losses) / max(len(losses), 1)


@torch.no_grad()
def predict_windows(model: nn.Module, seq: Dict):
    """E3: (station_id, window, y_true, y_pred, p_attack) listesi; window = ts // SNAPSHOT_STRIDE."""
    model.eval()
    rows = []
    snaps = seq["snapshots"]
    for logits, snap in zip(model.forward_all(snaps), snaps):
        m = snap.mask_w
        if not bool(m.any()):
            continue
        prob = F.softmax(logits, dim=-1)[:, 1].cpu()
        pred = logits.argmax(dim=-1).cpu()
        for i in torch.nonzero(m).flatten().tolist():
            rows.append((seq["station_ids"][i], int(snap.ts) // SNAPSHOT_STRIDE,
                         int(snap.y_w[i]), int(pred[i]), float(prob[i])))
    return rows


def _final_snap_loss(model: nn.Module, snaps, labels, loss_fn: str,
                     class_weights: Optional[torch.Tensor]) -> torch.Tensor:
    """Final-snapshot CE (or MSE) — matches eval distribution."""
    out = model(snaps)
    if loss_fn == "ce":
        return F.cross_entropy(out, labels, weight=class_weights)
    elif loss_fn == "mse":
        n_cls = out.size(-1)
        y_oh = F.one_hot(labels, num_classes=n_cls).float()
        return torch.mean((out - y_oh) ** 2)
    else:
        raise ValueError(f"loss_fn must be ce|mse, got {loss_fn!r}")


def _eval_f1(model: nn.Module, graph_sequences: List[Dict], unit: str = "window") -> float:
    """Quick F1 on a held-out set (no per-attack split)."""
    model.eval()
    all_true, all_pred = [], []
    if unit == "window":
        for seq in graph_sequences:
            for _, _, yt, yp, _ in predict_windows(model, seq):
                all_true.append(yt)
                all_pred.append(yp)
        return float(f1_score(all_true, all_pred, zero_division=0)) if all_true else 0.0
    with torch.no_grad():
        for seq in graph_sequences:
            snaps = seq["snapshots"]
            labels = seq["node_labels"].numpy()
            out = model(snaps)
            preds = out.argmax(dim=-1).cpu().numpy()
            all_true.extend(labels.tolist())
            all_pred.extend(preds.tolist())
    if not all_true:
        return 0.0
    return float(f1_score(all_true, all_pred, zero_division=0))


def merge_sequences(seqs: List[Dict]) -> Dict:
    """E9 mini-batch: ayni uzunlukta dizileri anlik goruntu basina ayrik birlesim (disjoint union) olarak birlestirir.
    Dugumler arasi kenar yok -> her dizinin ileri gecisi tek basina kosulmus gibidir (GRU dugum basina, GAT yalniz kenarlarda)."""
    T = len(seqs[0]["snapshots"])
    if any(len(s["snapshots"]) != T for s in seqs):
        raise ValueError("merge_sequences: anlik goruntu sayilari farkli")
    snaps = []
    for t in range(T):
        parts = [s["snapshots"][t] for s in seqs]
        off, eis, eas = 0, [], []
        for d in parts:
            eis.append(d.edge_index + off)
            ea = getattr(d, "edge_attr", None)
            if ea is not None:
                eas.append(ea)
            off += d.x.size(0)
        m = Data(x=torch.cat([d.x for d in parts]), edge_index=torch.cat(eis, dim=1),
                 edge_attr=torch.cat(eas) if len(eas) == len(parts) else None)
        m.y_w = torch.cat([d.y_w for d in parts])
        m.mask_w = torch.cat([d.mask_w for d in parts])
        m.ts = parts[0].ts
        snaps.append(m)
    return {"snapshots": snaps, "node_labels": torch.cat([s["node_labels"] for s in seqs])}


def _run_fingerprint(fingerprint, model, train, val, **kw):
    """Ayar + model bicimi + egitim/val verisinin icerigi. Baska kosunun kontrol noktasi sessizce surdurulmesin."""
    import hashlib
    h = hashlib.sha256()
    for part in (train, val or []):
        h.update(b"|")
        for s in part:
            for d in s["snapshots"]:
                for k in ("x", "edge_index", "edge_attr", "y_w", "mask_w"):
                    t = getattr(d, k, None)
                    if t is not None:
                        h.update(str(tuple(t.shape)).encode())
                        h.update(t.detach().cpu().contiguous().numpy().tobytes())
            h.update(s["node_labels"].cpu().numpy().tobytes())
    return fingerprint(data=h.hexdigest(), model=type(model).__name__,
                       shapes={k: tuple(v.shape) for k, v in model.state_dict().items()}, **kw)


def train_gnn(
    model: nn.Module,
    graph_sequences: List[Dict],
    epochs: int = 30,
    lr: float = 1e-3,
    val_sequences: Optional[List[Dict]] = None,
    patience: int = 0,
    loss_mode: str = "auto",       # "per_snap" | "final_snap" | "auto" (eski davranış)
    loss_fn: str = "ce",           # "ce" | "mse"
    class_weight: bool = True,
    unit: str = "window",          # E3: "window" (istasyon, 1 s) | "scenario" (eski: son anlik goruntu)
    weight_decay: float = 1e-4,    # E9
    batch_size: int = 1,           # E9: >1 -> karistirilmis mini-batch (ayrik birlesim); 1 = eski sabit sira
    sched: str = "none",           # E9: "none" | "plateau" (val F1 duzlesince lr/2)
    shuffle_seed: int = 0,
    ckpt=None,                     # ckpt.Checkpoint: epok basina atomik kayit, sinyalde kayipsiz durma; None = eski davranis
) -> nn.Module:
    """
    PHASE F: val_sequences ile best-checkpoint + early stopping (H7).
    loss_mode/loss_fn/class_weight ile H2/H4 ablation.

    Eski (backward-compat) davranış:
      - val_sequences=None, patience=0   → final-epoch eval (eski mantık)
      - loss_mode="auto"                  → hasattr(model,'forward_all') → per_snap, else final_snap
      - loss_fn="ce", class_weight=True  → eski default
    """
    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5,
                                                           patience=max(2, patience // 3))
                 if sched == "plateau" and val_sequences else None)
    if batch_size > 1 and unit != "window":
        raise ValueError("batch_size > 1 yalniz unit=window")
    shuf = np.random.default_rng(shuffle_seed)
    if unit == "window" and not hasattr(model, "forward_all"):
        raise ValueError(f"{type(model).__name__} forward_all yok; pencere birimi icin gerekli")
    cw_tensor = _compute_class_weights(graph_sequences, unit) if class_weight else None
    if cw_tensor is not None:
        print(f"  Class weights (benign, attack): {cw_tensor.tolist()}")
    else:
        print(f"  Class weights: disabled (PHASE F H4)")

    # Resolve "auto" loss_mode for backward compatibility
    if loss_mode == "auto":
        loss_mode = "per_snap" if hasattr(model, "forward_all") else "final_snap"

    use_per_snap = (loss_mode == "per_snap") and hasattr(model, "forward_all")

    best_val_f1: float = -1.0
    best_state: Optional[Dict] = None
    no_improve = 0
    use_val = val_sequences is not None and len(val_sequences) > 0

    start_epoch, skip, total0, done, fp = 0, 0, 0.0, False, None
    if ckpt is not None:
        from ckpt import fingerprint, set_rng_state
        fp = _run_fingerprint(fingerprint, model, graph_sequences, val_sequences, epochs=epochs, lr=lr, patience=patience,
                              loss_mode=loss_mode, loss_fn=loss_fn, class_weight=class_weight, unit=unit,
                              weight_decay=weight_decay, batch_size=batch_size, sched=sched, shuffle_seed=shuffle_seed)
        st = ckpt.load(fp)
        if st is not None:
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            if scheduler is not None:
                scheduler.load_state_dict(st["sched"])
            best_val_f1, best_state, no_improve = st["best_val_f1"], st["best_state"], st["no_improve"]
            start_epoch, skip, total0, done = st["epoch"], st["step"], st["total_loss"], st["done"]
            shuf.bit_generator.state = st["shuf"]
            set_rng_state(st["rng"])
            print(f"  Surduruluyor: epok {start_epoch + 1}, parti {skip}" + (" (egitim bitmis)" if done else ""), flush=True)

    def _save(epoch, step, total, shuf_state, done=False):
        ckpt.save({"model": model.state_dict(), "opt": opt.state_dict(),
                   "sched": scheduler.state_dict() if scheduler is not None else None,
                   "best_val_f1": best_val_f1, "best_state": best_state, "no_improve": no_improve,
                   "epoch": epoch, "step": step, "total_loss": total, "shuf": shuf_state, "done": done}, fp)

    for epoch in range(epochs if done else start_epoch, epochs):
        model.train()
        total_loss, first = (total0, skip) if epoch == start_epoch else (0.0, 0)
        shuf_state = shuf.bit_generator.state            # epok ortasindan surdururken ayni sira yeniden uretilir
        if batch_size > 1:
            order = shuf.permutation(len(graph_sequences))
            by_len: Dict[int, List[int]] = {}
            for i in order:
                by_len.setdefault(len(graph_sequences[i]["snapshots"]), []).append(int(i))
            epoch_seqs = [merge_sequences([graph_sequences[i] for i in idx[k:k + batch_size]])
                          for idx in by_len.values() for k in range(0, len(idx), batch_size)]
        else:
            epoch_seqs = graph_sequences
        for step, seq in enumerate(epoch_seqs):
            if step < first:
                continue
            if ckpt is not None and ckpt.stop:
                _save(epoch, step, total_loss, shuf_state)
                ckpt.exit()
            snaps = seq["snapshots"]
            labels = seq["node_labels"].to(DEVICE)
            opt.zero_grad()
            if unit == "window":
                loss = _window_loss(model, snaps, loss_fn, cw_tensor)
            elif use_per_snap:
                loss = _per_snap_loss(model, snaps, labels, loss_fn, cw_tensor)
            else:
                loss = _final_snap_loss(model, snaps, labels, loss_fn, cw_tensor)
            if not torch.is_tensor(loss):           # birimsiz parti (alici gorunumu: hic mesaj alinmamis): atla
                continue
            loss.backward()
            opt.step()
            total_loss += loss.item()

        train_loss = total_loss / max(len(epoch_seqs), 1)
        msg = f"  Epoch {epoch+1}/{epochs}  loss={train_loss:.4f}"

        if use_val:
            val_f1 = _eval_f1(model, val_sequences, unit)
            msg += f"  val_F1={val_f1:.4f}"
            if scheduler is not None:
                scheduler.step(val_f1)
            improved = val_f1 > best_val_f1
            if improved:
                best_val_f1 = val_f1
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
                msg += "  ✓best"
            else:
                no_improve += 1
                if patience > 0 and no_improve >= patience:
                    print(msg, flush=True)
                    print(f"  early-stop @ epoch {epoch+1} (no val improvement for {patience} epochs, best_val_F1={best_val_f1:.4f})", flush=True)
                    if ckpt is not None:
                        _save(epoch + 1, 0, 0.0, shuf.bit_generator.state, done=True)
                    break

        print(msg, flush=True)
        if ckpt is not None:
            _save(epoch + 1, 0, 0.0, shuf.bit_generator.state, done=epoch + 1 == epochs)
            if ckpt.stop:
                ckpt.exit()

    if use_val and best_state is not None:
        model.load_state_dict(best_state)
        print(f"  Restored best checkpoint (val_F1={best_val_f1:.4f})", flush=True)

    return model


@torch.no_grad()
def eval_gnn(
    model: nn.Module, graph_sequences: List[Dict], unit: str = "window", unit_rows: Optional[list] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Tuple[list, list]]]:
    """Returns (y_true, y_pred, y_score, per_attack_buckets).

    per_attack_buckets[attack_type] = (y_true_list, y_pred_list) — sadece o
    saldırı türünün senaryolarındaki node'ları kapsar; train_eval.py burada
    F1 hesaplar. Benign-only senaryolar (varsa) dışlanır.
    """
    model.eval()
    all_true, all_pred, all_score = [], [], []
    per_attack: Dict[str, Tuple[list, list]] = {}
    if unit == "window":
        # E3: per_attack[a] = o saldiri tipinin senaryolarindaki TUM birimler (tablosallarla ayni tanim)
        for seq in graph_sequences:
            att = seq.get("scenario_attack_type")
            for st, w, yt, yp, pr in predict_windows(model, seq):
                all_true.append(yt); all_pred.append(yp); all_score.append(pr)
                if att:
                    b = per_attack.setdefault(att, ([], []))
                    b[0].append(yt); b[1].append(yp)
                if unit_rows is not None:
                    unit_rows.append((seq.get("scenario_id"), st, w, yt, yp, pr, att or "benign_only"))
        return np.array(all_true), np.array(all_pred), np.array(all_score), per_attack
    for seq in graph_sequences:
        snaps = seq["snapshots"]
        labels = seq["node_labels"].numpy()
        out = model(snaps)
        probs = F.softmax(out, dim=-1)[:, 1].cpu().numpy()
        preds = out.argmax(dim=-1).cpu().numpy()
        all_true.extend(labels.tolist())
        all_pred.extend(preds.tolist())
        all_score.extend(probs.tolist())
        att = seq.get("scenario_attack_type")
        if att:
            bucket = per_attack.setdefault(att, ([], []))
            bucket[0].extend(labels.tolist())
            bucket[1].extend(preds.tolist())
    return np.array(all_true), np.array(all_pred), np.array(all_score), per_attack
