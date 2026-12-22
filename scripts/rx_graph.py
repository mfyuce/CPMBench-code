"""
E9 takip: alici merkezli yakinlik grafi (menzil + paket kaybi).

Ana E9'da graf senaryodaki TUM gondericilerin mesajlarindan kurulur. Burada her senaryoda K durust alici (CP araci, hic saldiri
mesaji gondermeyen) secilir; alici R, gonderici j'nin bir mesajini, ikisinin o adimdaki GERCEK konumlari arasindaki mesafeye bagli
bir olasilikla alir (Sybil/hayalet mesajlarinda verici saldirganin kendisidir: annotation `trueStationID`). Paket alim orani
lojistik: PDR(d) = 1 / (1 + exp((d - d50) / w)). Her mesaj bagimsiz kaybolur (sabit tohum; senaryo, alici).

Alicinin gorunumunde dugum ozellikleri, tutarlilik, algi ve yakinlik kenarlari ve pencere maskesi yalniz aldigi mesajlardan kurulur
(`build_scenario_graph_sequence(visible=..., receiver=...)`). Tahmin birimi (senaryo, alici, gonderici, pencere): alicinin o
pencerede en az bir mesajini aldigi gondericiler; alicinin kendisi birim degildir.
"""

import hashlib
import json
import pickle
import zlib
from pathlib import Path

import numpy as np

CHANNELS = {"orta": (300.0, 40.0), "kotu": (150.0, 30.0),     # (d50 m, w m)
            "ideal": (1e9, 1.0)}                               # kontrol: kayip yok (yalniz alici secimi ve birim kumesi)
RX_VERSION = "rx_v1"


def pdr(d, channel):
    d50, w = CHANNELS[channel]
    return 1.0 / (1.0 + np.exp((np.asarray(d, dtype=float) - d50) / w))


def truth_path(scenario_file: Path) -> Path:
    f = Path(scenario_file).resolve()
    return f.parent.parent / "truth" / f"{f.name[:-len('.jsonl')]}.truth.jsonl"


def load_truth(path: Path):
    pos = {}
    with open(path) as fp:
        for line in fp:
            r = json.loads(line)
            pos[r["timestep"]] = {a["id"]: (a["x"], a["y"]) for a in r["actors"]}
    return pos


def true_tx(scenario_file: Path):
    from annotations import ann_path, iter_public
    return [a.get("trueStationID", a["stationID"]) for a in iter_public(ann_path(Path(scenario_file)))]


def honest_receivers(records, tx, truth):
    bad = {r["stationID"] for r, t in zip(records, tx) if r["label"] != "benign" or t != r["stationID"]}
    bad |= {t for r, t in zip(records, tx) if r["label"] != "benign"}          # saldirgan araclar (sahte kimlikleri de)
    present = set().union(*[set(v) for v in truth.values()]) if truth else set()
    return sorted(({r["stationID"] for r in records} - bad) & present)


def visible_mask(records, tx, truth, receiver, channel, rng):
    vis = np.zeros(len(records), dtype=bool)
    u = rng.random(len(records))
    for i, (r, t) in enumerate(zip(records, tx)):
        if r["stationID"] == receiver:
            vis[i] = True
            continue
        p = truth.get(r["timestep"], {})
        if receiver not in p or t not in p:
            continue
        (xa, ya), (xb, yb) = p[receiver], p[t]
        vis[i] = u[i] < pdr(np.hypot(xa - xb, ya - yb), channel)
    return vis


def _seed(sid, receiver, channel):
    return zlib.crc32(f"{sid}|{receiver}|{channel}".encode())


def views(scenario_file, channel, k, sel_seed=2026):
    """(kayitlar, [(alici, gorunur maske), ...]); alici secimi kanaldan bagimsiz (ayni K alici her kanalda)."""
    from annotations import read_scenario
    f = Path(scenario_file)
    sid = f.name[:-len(".jsonl")]
    records = read_scenario(f)
    tx = true_tx(f)
    assert len(tx) == len(records)
    truth = load_truth(truth_path(f))
    cands = honest_receivers(records, tx, truth)
    rng = np.random.default_rng(zlib.crc32(f"{sid}|{sel_seed}".encode()))
    recv = sorted(rng.choice(cands, size=min(k, len(cands)), replace=False).tolist()) if cands else []
    return records, [(R, visible_mask(records, tx, truth, R, channel, np.random.default_rng(_seed(sid, R, channel))))
                     for R in recv]


def rx_tab_rows(scenario_file, channel, k):
    """Alici tarafi tablosal satirlar: mesaj ozellikleri (tutarlilik ve plausibility dahil) yalniz alicinin aldigi
    mesajlardan. scenarioID gecici olarak '<sid>|<alici>'; alicinin kendi mesajlari birim degil (cikarilir)."""
    from feature_extractor import _compute_consistency, _extract_row
    from world_frame import MATCHING
    records, vs = views(scenario_file, channel, k)
    rows = []
    for R, vis in vs:
        recs = []
        for r, v in zip(records, vis):
            if v:
                r = dict(r)
                r["scenarioID"] = f"{r['scenarioID']}|{R}"
                recs.append(r)
        if not recs:
            continue
        cons = _compute_consistency(recs)
        from feature_extractor import extra_for_records
        plaus = extra_for_records(recs)
        rows.extend(row for row in (_extract_row(r, cons, plaus) for r in recs) if row["station_id"] != R)
    return rows


def build_rx(scenario_file, feature_cols, edge_mode, prox, channel, k, sel_seed=2026):
    """Bir senaryonun K alici gorunumu: [seq, ...] (seq['receiver'], seq['rx_frac'] = alinan mesaj orani)."""
    from gnn_models import build_scenario_graph_sequence
    f = Path(scenario_file)
    records, vs = views(f, channel, k, sel_seed)
    out = []
    for R, vis in vs:
        seq = build_scenario_graph_sequence(f, feature_cols, edge_mode=edge_mode, proximity_threshold_m=prox,
                                            visible=vis.tolist(), receiver=R)
        if seq is None:
            continue
        others = np.array([r["stationID"] != R for r in records])
        seq["rx_frac"] = float(vis[others].mean()) if others.any() else 1.0
        out.append(seq)
    return out


def cache_path(cache_dir, scenario_file, edge_mode, prox, channel, k):
    from world_frame import matching_tag
    f = Path(scenario_file)
    key = f"{RX_VERSION}|{matching_tag()}|{f.resolve()}|{edge_mode}|{prox}|{channel}|{k}|{f.stat().st_mtime:.3f}"
    h = hashlib.sha1(key.encode()).hexdigest()[:12]
    return Path(cache_dir) / RX_VERSION / f"{channel}_{edge_mode}_p{prox:.0f}_k{k}" / f"{f.name[:-6]}_{h}.pkl"


def _job(a):
    f, feature_cols, edge_mode, prox, channel, k, cp = a
    if not cp.exists():
        seqs = build_rx(f, feature_cols, edge_mode, prox, channel, k)
        cp.parent.mkdir(parents=True, exist_ok=True)
        tmp = cp.with_suffix(".tmp")
        with open(tmp, "wb") as fp:
            pickle.dump(seqs, fp, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(cp)
    return str(cp)


def load_rx(dataset, scenario_ids, feature_cols, edge_mode, prox, channel, k, cache_dir, workers=1):
    """Senaryo listesi icin alici gorunumleri (duz liste). Onbellek yoksa kurar (workers > 1: paralel)."""
    import multiprocessing as mp
    files = [Path(dataset) / f"{s}.jsonl" for s in scenario_ids]
    jobs = [(f, feature_cols, edge_mode, prox, channel, k, cache_path(cache_dir, f, edge_mode, prox, channel, k))
            for f in files]
    todo = [j for j in jobs if not j[-1].exists()]
    if todo:
        if workers > 1:
            with mp.get_context("fork").Pool(workers) as pool:
                list(pool.imap_unordered(_job, todo, chunksize=2))
        else:
            for j in todo:
                _job(j)
    out = []
    for j in jobs:
        with open(j[-1], "rb") as fp:
            out.extend(pickle.load(fp))
    return out
