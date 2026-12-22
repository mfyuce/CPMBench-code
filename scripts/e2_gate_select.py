"""
E2: eslestirme kapisi validation'da secilir (test'e bakilmaz).
Her kapi icin ozellikler cikarilir, train'de LightGBM, val F1 (birim = istasyon x 1 s). Cikti JSON.

  python scripts/e2_gate_select.py --dataset D/v3 --gates 1 2 4 8 --features plaus --workers 32 --out results_r1/e2_gate.json
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lightgbm as lgb
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
import feature_extractor as fe
from eval_unit import make_units
from world_frame import set_matching


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--gates", type=float, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--features", choices=["base", "plaus"], default="plaus")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    res = {}
    for g in a.gates:
        set_matching("deployable", g)
        fe.set_feature_set(a.features)
        t0 = time.time()
        df = fe.load_dataset(a.dataset, cache_dir=Path.home() / ".cache" / "cpmbench", workers=a.workers, verbose=False)
        tr, va, _ = fe.scenario_split(df, seed=a.seed)
        utr, cols = make_units(tr, fe.FEATURE_COLS)
        uva, _ = make_units(va, fe.FEATURE_COLS)
        sc = StandardScaler().fit(utr[cols].values)
        clf = lgb.train({"objective": "binary", "num_leaves": 63, "learning_rate": 0.05, "verbose": -1,
                         "seed": a.seed, "num_threads": a.threads},
                        lgb.Dataset(sc.transform(utr[cols].values), label=utr["label_bin"].values), num_boost_round=300)
        f1 = f1_score(uva["label_bin"].values, (clf.predict(sc.transform(uva[cols].values)) > 0.5).astype(int))
        res[str(g)] = {"val_F1": round(float(f1), 4), "secs": round(time.time() - t0, 1)}
        print(g, res[str(g)], flush=True)
    best = max(res, key=lambda k: res[k]["val_F1"])
    out = {"features": a.features, "seed": a.seed, "per_gate": res, "selected_gate_m": float(best)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print("secilen kapi:", best)


if __name__ == "__main__":
    main()
