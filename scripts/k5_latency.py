"""
K5 (H2-9): tek cekirdekte cevrimici maliyet. Olculen: (a) tik basina alici ozellikleri (eslestirme + tutarlilik + plausibility),
(b) anlik goruntu basina LP-GNN ileri gecis, (c) birim basina LightGBM tahmini. Agirliklar sureyi etkilemez: LP rastgele
baslatilir, LightGBM secilen yapilandirma ve agac sayisiyla kucuk bir ornekte egitilir. Dogruluk RAPORLANMAZ.

  python scripts/k5_latency.py --dataset D/v3_t3fix --tune-out R/e9 --rerun-out R/e9_t3fix --seed 42 --out results/k5.json
"""
import argparse
import json
import platform
import resource
import time
from collections import defaultdict
from pathlib import Path

import numpy as np


def _q(x):
    x = np.asarray(x) * 1e3
    return {"n": len(x), "mean_ms": float(x.mean()), "median_ms": float(np.median(x)), "p99_ms": float(np.percentile(x, 99))}


def feature_times(files):
    from annotations import read_scenario
    from matching import TimestepView, consistency_from_view, edges_from_view, match_pairs
    from plausibility import _corroboration, _kinematics
    per_tick, kin, n = [], 0.0, 0
    for f in files:
        recs = read_scenario(f)
        by = defaultdict(list)
        for r in recs:
            by[r["timestep"]].append(r)
        t0 = time.perf_counter()
        _kinematics(recs)
        kin += time.perf_counter() - t0
        n += len(recs)
        for rs in by.values():
            t0 = time.perf_counter()
            v = TimestepView(rs)
            consistency_from_view(v, 4.0, match_pairs(v, 4.0))
            edges_from_view(v, 4.0)
            _corroboration(rs, 4.0)
            per_tick.append(time.perf_counter() - t0)
    return {"tick_features": _q(per_tick), "kinematics_per_message_ms": 1e3 * kin / n}


def lp_times(files, cfg, cols):
    import torch
    from e9_tune import GRAPHS
    from gnn_models import LocalTemporalPreservingGNNModel, build_scenario_graph_sequence
    mode, prox = GRAPHS[cfg["graph"]]
    seqs = [build_scenario_graph_sequence(f, cols, edge_mode=mode, proximity_threshold_m=prox) for f in files]
    ed = next((s.edge_attr.shape[1] for q in seqs for s in q["snapshots"] if s.edge_attr is not None and s.edge_attr.numel()), 4)
    m = LocalTemporalPreservingGNNModel(in_channels=seqs[0]["snapshots"][0].x.shape[1], recurrent_dim=cfg["hidden"], edge_dim=ed,
                                        dropout=cfg["dropout"], heads=cfg["heads"], gat_layers=cfg["gat_layers"],
                                        variant=cfg.get("variant", "full"), conv=cfg.get("conv", "gatv2")).eval()
    from gnn_models import predict_windows
    t = []
    with torch.no_grad():
        predict_windows(m, seqs[0])                                    # isinma
        for q in seqs:
            t0 = time.perf_counter()
            predict_windows(m, q)
            t.append((time.perf_counter() - t0) / len(q["snapshots"]))
    return _q(t)


def lgbm_times(files, cfg, n_trees, cols):
    import lightgbm as lgb
    import pandas as pd
    from eval_unit import make_units
    from feature_extractor import _rows_for_file
    df = pd.DataFrame([r for f in files for r in _rows_for_file(f)])
    u, uc = make_units(df, cols)
    X, y = u[uc].values, u["label_bin"].values
    pr = {"objective": "binary", "num_leaves": cfg["num_leaves"], "learning_rate": cfg["learning_rate"],
          "min_child_samples": cfg["min_child_samples"], "verbose": -1, "num_threads": 1}
    m = lgb.train(pr, lgb.Dataset(X, label=y), num_boost_round=n_trees)
    t = []
    for i in range(min(500, len(X))):
        t0 = time.perf_counter()
        m.predict(X[i:i + 1], num_threads=1)
        t.append(time.perf_counter() - t0)
    return {**_q(t), "trees": int(m.num_trees())}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--tune-out", type=Path, required=True)
    p.add_argument("--rerun-out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-scenarios", type=int, default=14)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    from e9_tune import _setup
    _setup(1)
    from annotations import scenario_files
    from feature_extractor import FEATURE_COLS
    files = scenario_files(a.dataset)
    files = files[:: max(1, len(files) // a.n_scenarios)][: a.n_scenarios]
    sel = json.loads((a.tune_out / "secim.json").read_text())["secim"]
    rr = {f: json.loads((a.rerun_out / "sel" / f"s{a.seed}" / f"{f}.json").read_text()) for f in ("lp", "lgbm")}
    cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    res = {"cpu": cpu, "threads": 1, "scenarios": [f.name for f in files], **feature_times(files),
           "lp_snapshot": lp_times(files, sel[f"lp_s{a.seed}"]["config"], FEATURE_COLS),
           "lgbm_unit": lgbm_times(files, sel[f"lgbm_s{a.seed}"]["config"], rr["lgbm"]["best_iter"], FEATURE_COLS),
           "train_secs": {f: r["secs"] for f, r in rr.items()},
           "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
