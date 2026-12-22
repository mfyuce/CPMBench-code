"""GNN dizileri, hizli yol: tutarlilik + akran dogrulama degerleri egitim_D2/rows/*.pkl'den (d2_extract, ayni kod) okunur, algi kenarlari
vektorel; gerisi degismeden gnn_models.build_scenario_graph_sequence (5ba5b06). Yalniz egitimin okuyacagi (graf, kosul, senaryo) uclusu.
python d2_seq.py check N | run ISCI"""
import sys, os, json, csv, time, pickle, random, collections
from pathlib import Path
import d2_extract as X                                   # e9_tune._setup cagirir
import torch, numpy as np
import multiprocessing as mp
import train_eval as te, gnn_models as gm, plausibility as pl, e9_tune as e
from annotations import scenario_path
from feature_extractor import FEATURE_COLS
from matching import TimestepView, _cost
from world_frame import MATCHING
F, D, CACHE = X.F, X.D, X.CACHE
_S = {"cons": None, "plaus": None, "edges": {}}

def edges_fast(view, g):
    out = []
    P = np.stack([view.self_pv[s] for s in view.stations])
    for A in view.stations:
        oa = view.objs[A]
        if len(oa) == 0: continue
        m = _cost(oa, P)[0].min(0) <= g
        out += [(A, B) for B, ok in zip(view.stations, m) if ok and B != A and B not in view.rsu]
    return out

def cons_edges(recs):
    t = recs[0]["timestep"]
    if t not in _S["edges"]:
        _S["edges"][t] = (_S["cons"][t], edges_fast(TimestepView(list(recs)), MATCHING["gate_m"]))
    return _S["edges"][t]

assert MATCHING["mode"] == "deployable" and MATCHING["features"] == "plaus" and gm.GNN_CFG["window"] == "all"
gm.consistency_and_edges = cons_edges
pl.plausibility_for_records = lambda recs: _S["plaus"]

def load_rows(f):
    with open(X.rp(f), "rb") as fp: rows = pickle.load(fp)
    c, p = collections.defaultdict(dict), {}
    for r in rows:
        c[r["timestep"]][r["station_id"]] = (r["mean_agreement"], r["min_agreement"], r["pos_variance"])
        p[(r["timestep"], r["station_id"])] = [r[k] for k in pl.PLAUS_COLS]
    _S.update(cons=c, plaus=p, edges={})

def build(f, g):
    m, d = e.GRAPHS[g]
    return gm.build_scenario_graph_sequence(f, FEATURE_COLS, edge_mode=m, proximity_threshold_m=d)

def cpath(f, g): m, d = e.GRAPHS[g]; return te._gnn_cache_path(CACHE, f, m, d)

def needed():
    T = json.loads((Path.home() / "cpmbench_r1/results_r1/e10/secim.json").read_text())["secim"]
    out = collections.defaultdict(set)
    for s in range(42, 47):
        g = T[f"lp_s{s}"]["config"]["graph"]; md = D / f"mix/s{s}/MIX/n38/ldm"
        for r in csv.DictReader(open(md / "mixed.csv")):
            out[scenario_path(md, r["scenario_id"]).resolve()].add(g)
            if r["split"] == "test":
                for c in X.conds: out[scenario_path(D / c / "MIX/n38/ldm", r["scenario_id"]).resolve()].add(g)
    return out

def job(a):
    f, gs = a; torch.set_num_threads(1)
    gs = [g for g in gs if not te._cache_fresh(cpath(f, g), f)]
    if gs: load_rows(f)
    for g in gs:
        q, cp = build(f, g), cpath(f, g); cp.parent.mkdir(parents=True, exist_ok=True)
        tmp = cp.with_suffix(f".pkl.tmp{os.getpid()}")
        with open(tmp, "wb") as fp: pickle.dump(q, fp, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(cp)
    return len(gs)

def same(a, b):
    if type(a) is not type(b): return False
    if isinstance(a, torch.Tensor): return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict): return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)): return len(a) == len(b) and all(map(same, a, b))
    if hasattr(a, "to_dict"): return same(a.to_dict(), b.to_dict())
    return a == b

def chk(a):
    f, g = a; t = time.time(); torch.set_num_threads(1); load_rows(f); q = build(f, g)
    with open(cpath(f, g), "rb") as fp: old = pickle.load(fp)
    return g, f.parts[-5], f.name[:6], q["scenario_attack_type"], same(q, old), round(time.time() - t, 1), sum(s.edge_index.shape[1] for s in q["snapshots"])

if __name__ == "__main__":
    N = needed(); n = int(sys.argv[2])
    if sys.argv[1] == "check":
        T0 = X.F / "logs"; have = collections.defaultdict(list)
        for f in {f.resolve() for d in X.dirs[:4] for f in X.fe.scenario_files(d)}:
            for g in ("perception_p100", "proximity_p50", "proximity_p100"):
                if te._cache_fresh(cpath(f, g), f): have[g].append((f, g))
        print({g: len(v) for g, v in have.items()}, flush=True); random.seed(0)
        J = [x for v in have.values() for x in random.sample(sorted(v), min(n, len(v)))]
        with mp.get_context("fork").Pool(12) as p: R = p.map(chk, J, chunksize=1)
        for r in R: print(*r)
        print(f"KONTROL {'GECTI' if len(R) == 3 * n and all(r[4] for r in R) else 'KALDI'} {sum(r[4] for r in R)}/{len(R)}")
    else:
        J = sorted(N.items()); random.seed(0); random.shuffle(J); t0 = time.time(); k = 0
        print(f"{len(J)} dosya, {sum(len(g) for g in N.values())} dizi", flush=True)
        with mp.get_context("fork").Pool(n) as p:
            for i, c in enumerate(p.imap_unordered(job, J, chunksize=1), 1):
                k += c
                if i % 100 == 0: print(i, k, f"{time.time()-t0:.0f}s", flush=True)
        miss = [(f, g) for f, gs in J for g in gs if not te._cache_fresh(cpath(f, g), f)]
        print(f"yazilan {k}, eksik {len(miss)}"); 
        if miss: sys.exit(1)
        print("DIZI bitti", flush=True)
