"""
Egitim kosulu (A), S1_OZET madde 3: algi grafinda komsusuz istasyon orani. Tanim (sensor oturumu, 20 Ara): egitimin kullandigi
graf kurucusuyla (gnn_models.build_scenario_graph_sequence, e9_tune._setup ile ayni eslestirme/ozellik/pencere ayari) kurulan her
anlik goruntude, tahmin birimi olan (mask_w) istasyonlardan giris derecesi 0 olanlarin payi. Birim (istasyon, anlik goruntu).
Ayni betik R1 verisinde (v4) ve sensorlu veride (n38) kosulur; olcut "sensorlu n38 R1'den belirgin dusuk" (S1_OZET 3).

  python scripts/komsusuz_oran.py --dataset D --out o.json [--graph perception_p100] [--workers 32] [--n 0 (hepsi)]
"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np


def _one(args):
    path, graph = args
    import e9_tune as T
    T._setup(1)
    from feature_extractor import FEATURE_COLS
    from gnn_models import build_scenario_graph_sequence
    mode, prox = T.GRAPHS[graph]
    seq = build_scenario_graph_sequence(Path(path), FEATURE_COLS, edge_mode=mode, proximity_threshold_m=prox)
    if seq is None:
        return path, 0, 0
    units = iso = 0
    for s in seq["snapshots"]:
        m = s.mask_w.numpy()
        deg = np.bincount(s.edge_index[1].numpy(), minlength=len(m)) if s.edge_index.numel() else np.zeros(len(m), int)
        units += int(m.sum())
        iso += int(((deg == 0) & m).sum())
    return path, units, iso


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--graph", default="perception_p100")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n", type=int, default=0, help="0 = butun senaryolar; >0 = esit aralikli alt kume")
    a = ap.parse_args(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    from annotations import scenario_files
    files = scenario_files(a.dataset)
    if a.n:
        files = files[:: max(1, len(files) // a.n)][: a.n]
    with Pool(a.workers) as p:
        res = p.map(_one, [(str(f), a.graph) for f in files], chunksize=1)
    units = sum(r[1] for r in res)
    iso = sum(r[2] for r in res)
    per = [r[2] / r[1] for r in res if r[1]]
    out = {"dataset": str(a.dataset), "graph": a.graph, "gnn_window": os.environ.get("CPM_GNN_WINDOW", "tick"),
           "n_scenarios": len(files), "units": units, "isolated": iso, "ratio": iso / units if units else None,
           "scenario_ratio_median": float(np.median(per)) if per else None,
           "scenario_ratio_p10_p90": [float(np.percentile(per, 10)), float(np.percentile(per, 90))] if per else None}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
