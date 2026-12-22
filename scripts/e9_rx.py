"""
E9 takip: alici merkezli yakinlik grafi ile ayarli modeller (secim SONRASI; yeniden ayar yok).

Her tohumda ana E9 taramasinin secimi (`secim.json`, yalniz val) kullanilir: LP-GNN (secilen yakinlik grafiyla), LightGBM ve
LightGBM+komsu. Egitim, val ve test alici gorunumleriyle kurulur (`rx_graph.py`); birim (senaryo, alici, gonderici, pencere).
Komsu ozetleri alicinin grafindan (`nbr_features._agg_seq`). Tablosal mesaj ozellikleri alicidan bagimsiz (tum mesajlarla
hesaplanmis tutarlilik dahil): GBM'ler lehine bir sinir, raporda yazilir. Esik val'de.

  python scripts/e9_rx.py prep --dataset D --channel orta --workers 32
  python scripts/e9_rx.py run  --dataset D --tune-out E9 --out OUT --channel orta --family lp --seed 42
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from e9_tune import GRAPHS, _setup, best_threshold, load_split, _fit_lgbm
from nbr_features import NBR_GRAPHS, _agg_seq

RKEY = ["scenario_id", "receiver", "station_id", "window"]
K_RX = 3


def _cache_dir(a):
    return Path(a.cache_dir) if a.cache_dir else Path.home() / ".cache" / "cpmbench"


def rx_seqs(a, sids, graph):
    from feature_extractor import FEATURE_COLS
    from rx_graph import load_rx
    mode, prox = GRAPHS[graph]
    return load_rx(a.dataset, sids, FEATURE_COLS, mode, prox, a.channel, K_RX, _cache_dir(a), workers=a.workers)


def rx_tab(a):
    """Alici tarafi tablosal mesaj satirlari (tum senaryolar; onbellek). scenario_id = '<sid>|<alici>'."""
    import hashlib
    import multiprocessing as mp
    import pickle
    from annotations import scenario_files
    from rx_graph import RX_VERSION, rx_tab_rows
    from world_frame import matching_tag
    files = scenario_files(Path(a.dataset))
    key = hashlib.sha1(f"{RX_VERSION}|tab|{matching_tag()}|{Path(a.dataset).resolve()}|{a.channel}|{K_RX}|{len(files)}"
                       .encode()).hexdigest()[:12]
    cp = _cache_dir(a) / RX_VERSION / f"tab_{a.channel}_{key}.pkl"
    if cp.exists():
        return pd.read_pickle(cp)
    with mp.get_context("fork").Pool(max(a.workers, 1)) as pool:
        parts = pool.starmap(rx_tab_rows, [(f, a.channel, K_RX) for f in files], chunksize=2)
    df = pd.DataFrame([r for part in parts for r in part])
    cp.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(cp)
    return df


def prep(a):
    _setup(a.threads)
    from feature_extractor import load_dataset
    t0 = time.time()
    print(f"{a.channel} tablosal (alici tarafi): {len(rx_tab(a)):,} mesaj ({time.time()-t0:.0f}s)", flush=True)
    sids = sorted(load_dataset(Path(a.dataset), cache_dir=_cache_dir(a))["scenario_id"].unique())
    graphs = {"proximity_p50", "proximity_only_p100"}
    for g in sorted(graphs):
        t0 = time.time()
        seqs = rx_seqs(a, sids, g)
        fr = np.mean([s["rx_frac"] for s in seqs])
        print(f"{a.channel} {g}: {len(seqs)} gorunum, ort. alim orani {fr:.3f} ({time.time()-t0:.0f}s)", flush=True)


def _rows_lp(model, seqs):
    from gnn_models import predict_windows
    rows = []
    for s in seqs:
        for st, w, yt, _, p in predict_windows(model, s):
            rows.append((s["scenario_id"], s["receiver"], st, w, yt, p))
    return pd.DataFrame(rows, columns=RKEY + ["y_true", "p_attack"])


def run_lp(a, cfg, split):
    import copy
    import torch
    import train_eval as te
    from gnn_models import LocalTemporalPreservingGNNModel, train_gnn
    seqs = [copy.deepcopy(rx_seqs(a, d["scenario_id"].unique().tolist(), cfg["graph"])) for d in split]
    stats = te.normalize_gnn_sequences(seqs[0])
    for s in seqs[1:]:
        te.normalize_gnn_sequences(s, stats=stats)
    tr, va, ts = seqs
    torch.manual_seed(a.seed)
    in_ch = tr[0]["snapshots"][0].x.shape[1]
    model = LocalTemporalPreservingGNNModel(in_channels=in_ch, recurrent_dim=cfg["hidden"], edge_dim=4,
                                            dropout=cfg["dropout"], heads=cfg["heads"], gat_layers=cfg["gat_layers"])
    model = train_gnn(model, tr, epochs=cfg["max_epochs"], lr=cfg["lr"], val_sequences=va, patience=cfg["patience"],
                      unit="window", weight_decay=cfg["weight_decay"], batch_size=cfg["batch_size"],
                      sched=cfg["sched"], shuffle_seed=a.seed)
    return _rows_lp(model, va), _rows_lp(model, ts)


def nbr_rx(a, sids):
    """Alici gorunumlerinden komsu ozetleri; satirlar = alicinin o pencerede mesaj aldigi gondericiler (birim kumesi)."""
    parts = []
    for tag, (mode, prox) in NBR_GRAPHS.items():
        g = f"{mode}_p{prox:.0f}"
        rows = []
        for s in rx_seqs(a, sids, g):
            d = _agg_seq(s, tag).assign(receiver=s["receiver"])
            if not parts:                                # etiket: LP ile ayni (alicinin aldigi mesajlardan, y_w)
                y = {(s["station_ids"][i], int(sn.ts) // 10): int(sn.y_w[i])
                     for sn in s["snapshots"] for i in sn.mask_w.nonzero().flatten().tolist()}
                d["y_rx"] = [y[(st, w)] for st, w in zip(d["station_id"], d["window"])]
            rows.append(d)
        parts.append(pd.concat(rows, ignore_index=True))
    t = parts[0].merge(parts[1], on=RKEY, how="outer")
    assert t["y_rx"].notna().all()
    return t.fillna(0.0)


def run_tab(a, cfg, split, use_nbr, rx_feats=False):
    from eval_unit import make_units, KEY
    from feature_extractor import FEATURE_COLS
    from sklearn.preprocessing import StandardScaler
    rxdf = rx_tab(a) if rx_feats else None
    out = []
    for d in split:
        sids = d["scenario_id"].unique().tolist()
        nb = nbr_rx(a, sids)
        if rx_feats:                                     # mesaj ozellikleri de yalniz alicinin aldiklarindan
            base = rxdf["scenario_id"].str.split("|").str[0]
            u, cols = make_units(rxdf[base.isin(set(sids))], FEATURE_COLS)
            sr = u["scenario_id"].str.split("|", expand=True)
            u = u.assign(scenario_id=sr[0], receiver=sr[1].astype(int))
            m = nb.merge(u, on=RKEY, how="inner")
            assert len(m) == len(nb) == len(u), (len(m), len(nb), len(u))
            assert (m["y_rx"].astype(int) == m["label_bin"]).all()
        else:
            u, cols = make_units(d, FEATURE_COLS)
            m = nb.merge(u, on=KEY, how="inner")        # birim kumesi = alicinin aldigi (gonderici, pencere)
            assert len(m) == len(nb), (len(m), len(nb))
        ncols = [c for c in nb.columns if c.startswith("nb_")] if use_nbr else []
        out.append((m, cols + ncols))
    cols = out[0][1]
    sc = StandardScaler().fit(out[0][0][cols].values)
    tr, va, ts = [(sc.transform(m[cols].values), m["y_rx"].astype(int).values, m[RKEY].reset_index(drop=True))
                  for m, _ in out]
    pred, _ = _fit_lgbm(cfg, tr, va, a.seed, a.threads)
    return va[2].assign(y_true=va[1], p_attack=pred(va[0])), ts[2].assign(y_true=ts[1], p_attack=pred(ts[0]))


NAME = {"lp": "LP-GNN", "lgbm": "LightGBM", "lgbm_nbr": "LightGBM+komsu",
        "lgbm_rxf": "LightGBM-alici", "lgbm_nbr_rxf": "LightGBM+komsu-alici"}   # -alici: mesaj ozellikleri de alici tarafi


def run(a):
    _setup(a.threads)
    base = Path(a.out) / a.channel / f"s{a.seed}" / a.family
    if base.with_suffix(".json").exists():
        return
    base.parent.mkdir(parents=True, exist_ok=True)
    fam = a.family.removesuffix("_rxf")
    sel = json.loads((Path(a.tune_out) / "secim.json").read_text())["secim"][f"{fam}_s{a.seed}"]
    cfg = sel["config"]
    t0 = time.time()
    split = load_split(a.dataset, a.seed, _cache_dir(a))
    if a.family == "lp":
        val, test = run_lp(a, cfg, split)
    else:
        val, test = run_tab(a, cfg, split, fam == "lgbm_nbr", rx_feats=a.family.endswith("_rxf"))
    thr, vf1 = best_threshold(val["y_true"].values, val["p_attack"].values)
    test["y_pred"] = (test["p_attack"] >= thr).astype(int)
    test.to_csv(base.parent / f"pred_units_{NAME[a.family]}.csv.gz", index=False)
    res = {"channel": a.channel, "seed": a.seed, "family": a.family, "trial": sel.get("trial"), "val_F1": vf1,
           "threshold": thr, "test_F1": float(f1_score(test["y_true"], test["y_pred"], zero_division=0)),
           "n_test_units": len(test), "secs": round(time.time() - t0, 1)}
    base.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print(res, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for n in ("prep", "run"):
        s = sub.add_parser(n)
        s.add_argument("--dataset", required=True); s.add_argument("--channel", required=True, choices=["orta", "kotu", "ideal"])
        s.add_argument("--threads", type=int, default=4); s.add_argument("--workers", type=int, default=1)
        s.add_argument("--cache-dir", default=None)
        if n == "run":
            s.add_argument("--tune-out", required=True); s.add_argument("--out", required=True)
            s.add_argument("--family", required=True, choices=list(NAME)); s.add_argument("--seed", type=int, required=True)
    a = p.parse_args(argv)
    {"prep": prep, "run": run}[a.cmd](a)


if __name__ == "__main__":
    main()
