"""
E9 ek deney: tablosal birimlere komsuluk ozet ozellikleri (LP-GNN'in gordugu tek adimlik yakinlik bilgisinin tablosal karsiligi).

Her (senaryo, istasyon, pencere w) icin, anlik goruntu ts = 10w'deki grafta i'ye gelen kenarlarin kaynaklari (j -> i; GATv2'nin
topladigi yon) uzerinden: derece, komsu ham dugum ozelliklerinin ortalamasi ve en buyugu (28 + 28), kenar ozniteliginin
(hiz/heading/ivme/tutarlilik farki) ortalamasi ve en buyugu (4 + 4). Iki graf: LP'nin sectigi `proximity_p50` (algi U 50 m) ve
`proximity_only_p100`. Kaynak: GNN dizi onbellegi (ham, normalize edilmemis x; ayni alici-tarafi bilgi). Yalniz o anki pencere
(zamansal komsu baglami yok: bu bilincli olarak LP'nin GRU'su ile ayni degil).
"""

import multiprocessing as mp
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

NBR_GRAPHS = {"p50": ("proximity", 50.0), "o100": ("proximity_only", 100.0)}


def _agg_seq(seq, tag):
    rows = []
    sids = seq["station_ids"]
    e = 4                                                       # hic birimi olmayan dizi (alici gorunumu) icin de sutunlar
    for snap in seq["snapshots"]:
        x, ei, ea = snap.x, snap.edge_index, snap.edge_attr
        n, f = x.shape
        m = snap.mask_w
        if not bool(m.any()):
            continue
        src, dst = ei[0], ei[1]
        deg = torch.bincount(dst, minlength=n).float()
        s_x = torch.zeros(n, f).index_add_(0, dst, x[src])
        mx_x = torch.full((n, f), float("nan")).scatter_reduce(0, dst[:, None].expand(-1, f), x[src], "amax",
                                                               include_self=False)
        e = ea.shape[1] if ea is not None and ea.numel() else 4
        s_e = torch.zeros(n, e)
        mx_e = torch.full((n, e), float("nan"))
        if ea is not None and ea.numel():
            s_e.index_add_(0, dst, ea)
            mx_e = mx_e.scatter_reduce(0, dst[:, None].expand(-1, e), ea, "amax", include_self=False)
        d = deg.clamp(min=1)[:, None]
        feat = torch.cat([deg[:, None], s_x / d, mx_x, s_e / d, mx_e], dim=1)
        feat = torch.nan_to_num(feat, nan=0.0)                  # komsusuz dugum: derece 0, ozetler 0
        w = int(snap.ts) // 10
        for i in torch.nonzero(m).flatten().tolist():
            rows.append((seq["scenario_id"], sids[i], w, *feat[i].tolist()))
    cols = (["scenario_id", "station_id", "window", f"nb_{tag}_deg"] + [f"nb_{tag}_mean{k}" for k in range(x.shape[1])]
            + [f"nb_{tag}_max{k}" for k in range(x.shape[1])] + [f"nb_{tag}_emean{k}" for k in range(e)]
            + [f"nb_{tag}_emax{k}" for k in range(e)])
    return pd.DataFrame(rows, columns=cols)


def _job(a):
    path, tag = a
    with open(path, "rb") as fp:
        return _agg_seq(pickle.load(fp), tag)


def nbr_table(dataset: Path, cache_dir: Path, workers: int = 16) -> pd.DataFrame:
    """Iki graf icin komsuluk ozetleri; (scenario_id, station_id, window) anahtarli. Onbellege yazar."""
    import train_eval as te
    from world_frame import matching_tag
    import hashlib
    from gnn_models import gnn_cfg_tag
    files = sorted(f for f in Path(dataset).glob("*.jsonl") if not f.name.endswith(".ann.jsonl"))
    # denetim 8.5: veri (jsonl + ann) mtime'i ve GNN girdi ayari anahtara girer (eskiden yalniz yol)
    newest = max((te._scenario_mtime(f) for f in files), default=0.0)
    key = hashlib.sha1(f"nbr_v1|{matching_tag()}|{gnn_cfg_tag()}|{Path(dataset).resolve()}|{newest:.3f}"
                       .encode()).hexdigest()[:12]
    out = cache_dir / f"nbr_{key}.pkl"
    if out.exists():
        return pd.read_pickle(out)
    tables = []
    for tag, (mode, prox) in NBR_GRAPHS.items():
        paths = [te._gnn_cache_path(cache_dir, f, mode, prox) for f in files]
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{tag}: {len(missing)} onbellek yok (once e9_tune.py prep)")
        with mp.get_context("fork").Pool(workers) as pool:
            tables.append(pd.concat(pool.map(_job, [(p, tag) for p in paths], chunksize=4), ignore_index=True))
    t = tables[0].merge(tables[1], on=["scenario_id", "station_id", "window"], how="outer")
    t = t.fillna(0.0)
    t.to_pickle(out)
    return t
