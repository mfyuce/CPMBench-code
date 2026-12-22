"""
E9 : LP-GNN ayar taramasi + GBM'lere (LightGBM, XGBoost) esit deneme butcesi.

Protokol (TODO.md E9): v3, alici-tarafi eslestirme (4 m), 28 ozellik, birim (istasyon, 1 s), senaryo bolmesi 70/15/15,
bolme tohumlari 42-46. Her (aile, tohum) icin K deneme: deneme 0 = mevcut varsayilan, 1.. = sabit arama tohumundan cekilen
yapilandirmalar (tohumlar arasi ayni liste). Her deneme train'de egitilir; erken durdurma, karar esigi ve SECIM yalniz val'de.
Test tahminleri her denemede yazilir ama `select` once secimi (yalniz val JSON'larindan) diske yazar, sonra yalniz secilen
denemenin test dosyasini acar.

  python scripts/e9_tune.py configs --family lp                       # uzaydan cekilen listeyi goster
  python scripts/e9_tune.py prep --dataset D/v3 --workers 32          # graf onbellekleri (yakinlik kurgulari)
  python scripts/e9_tune.py worker --dataset D/v3 --out R/e9 --families lp --name g0a
  python scripts/e9_tune.py select --out R/e9 --manifest D/v3/manifest.csv
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

K_DEFAULT = 24
SEARCH_SEED = 2026
SEEDS = [42, 43, 44, 45, 46]
FAMILIES = ("lp", "lgbm", "xgb", "lgbm_nbr", "xgb_nbr")
# _nbr: ayni GBM + komsuluk ozet ozellikleri (nbr_features.py); yapilandirma listesi taban aileyle AYNI
BASE = {"lgbm_nbr": "lgbm", "xgb_nbr": "xgb"}
GRAPHS = {"perception_p100": ("perception", 100.0), "proximity_p50": ("proximity", 50.0),
          "proximity_p100": ("proximity", 100.0), "proximity_only_p100": ("proximity_only", 100.0),
          "expected_p80": ("expected", 80.0)}     # E10.3 beklenen-gorus grafi (yalniz E10 arama uzayinda)
GRAPHS_E9 = ["perception_p100", "proximity_p50", "proximity_p100", "proximity_only_p100"]   # E9 uzayi (yeniden uretilebilir)
# E10.5 (Y6): arama uzayi surumu ortam degiskeniyle. "e9" = E9 (degismez; consensus_trial/rerun eski secimleri ayni
# yapilandirmalarla geri kurar); "e10" = LP uzayina beklenen-gorus grafi ve komsu katmani (gatv2 | transformer) eklenir.
# GBM uzaylari ve butce (K) iki surumde ayni.
SPACE = os.environ.get("CPM_SEARCH_SPACE", "e9")

DEFAULTS = {
    # train_eval'in R1 ana kosusundaki LP ayari (recurrent_dim 16, 40 epok, sabir 10)
    "lp": {"hidden": 16, "gat_layers": 1, "heads": 2, "dropout": 0.5, "lr": 1e-3, "weight_decay": 1e-4,
           "batch_size": 1, "graph": "perception_p100", "max_epochs": 40, "patience": 10, "sched": "none"},
    "lgbm": {"num_leaves": 63, "learning_rate": 0.05, "min_child_samples": 20, "feature_fraction": 0.8,
             "bagging_fraction": 0.8, "lambda_l2": 0.0, "max_rounds": 500, "es": 30},
    "xgb": {"max_depth": 6, "learning_rate": 0.05, "min_child_weight": 1, "subsample": 1.0,
            "colsample_bytree": 1.0, "reg_lambda": 1.0, "max_rounds": 500, "es": 30},
}


def _logu(r, lo, hi):
    return float(np.exp(r.uniform(np.log(lo), np.log(hi))))


def _draw(family, r):
    if family == "lp":
        return {"hidden": r.choice([16, 32, 64, 128]), "gat_layers": r.choice([1, 2]), "heads": r.choice([1, 2, 4]),
                "dropout": r.choice([0.0, 0.1, 0.3, 0.5]), "lr": _logu(r, 2e-4, 3e-3),
                "weight_decay": r.choice([0.0, 1e-5, 1e-4, 1e-3]), "batch_size": r.choice([1, 4, 8]),
                "graph": r.choice(GRAPHS_E9), "max_epochs": 200, "patience": r.choice([10, 20, 30]),
                "sched": r.choice(["none", "plateau"])}
    if family == "lp10":
        c = _draw("lp", r)
        c["graph"] = r.choice(list(GRAPHS))
        c["conv"] = r.choice(["gatv2", "transformer"])
        return c
    if family == "lgbm":
        return {"num_leaves": r.choice([15, 31, 63, 127, 255]), "learning_rate": _logu(r, 0.01, 0.2),
                "min_child_samples": r.choice([10, 20, 50, 100]), "feature_fraction": r.uniform(0.5, 1.0),
                "bagging_fraction": r.uniform(0.5, 1.0), "lambda_l2": r.choice([0.0, 1.0, 10.0]),
                "max_rounds": 3000, "es": 100}
    if family == "xgb":
        return {"max_depth": r.choice([4, 6, 8, 10]), "learning_rate": _logu(r, 0.01, 0.2),
                "min_child_weight": r.choice([1, 5, 10]), "subsample": r.uniform(0.5, 1.0),
                "colsample_bytree": r.uniform(0.5, 1.0), "reg_lambda": r.choice([0.0, 1.0, 10.0]),
                "max_rounds": 3000, "es": 100}
    raise ValueError(family)


def sample_configs(family, k=K_DEFAULT, search_seed=SEARCH_SEED):
    """Deneme 0 = varsayilan; 1..k-1 sabit tohumla cekilir (aile basina ayri akis, tohumlar arasi ayni)."""
    family = BASE.get(family, family)
    if SPACE == "e10" and family == "lp":
        r = random.Random(f"{search_seed}:lp10")
        return [dict(DEFAULTS["lp"])] + [_draw("lp10", r) for _ in range(k - 1)]
    r = random.Random(f"{search_seed}:{family}")
    return [dict(DEFAULTS[family])] + [_draw(family, r) for _ in range(k - 1)]


def best_threshold(y, p):
    """Val F1'i en yuksek esik (yalniz val'de kullanilir). 0.5 aday listesinde."""
    cand = np.unique(np.concatenate([np.quantile(p, np.linspace(0.005, 0.995, 199)), [0.5]]))
    f = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in cand]
    i = int(np.argmax(f))
    return float(cand[i]), float(f[i])


# ─── Veri ─────────────────────────────────────────────────────────────────────

def _setup(threads):
    from world_frame import set_acc_resid, set_matching
    from feature_extractor import set_feature_set
    from gnn_models import set_gnn_window
    set_matching("deployable", 4.0)
    set_acc_resid(os.environ.get("CPM_ACC_RESID", "abs"))      # signed: isaretli hiz degisimi
    set_feature_set(os.environ.get("CPM_FEATURES", "plaus"))   # R1 replay ek deneyi: plaus_lag
    # E10.2: GNN pencere modu ortam degiskeniyle (varsayilan eski "tick"); onbellek anahtarina ve sonuc json'una girer
    set_gnn_window(os.environ.get("CPM_GNN_WINDOW", "tick"))
    import torch
    torch.set_num_threads(threads)
    # aarch64 CPU: mkldnn/ACL degisken graf boyutlarinda bellek sizdiriyor (LP epoch basina ~8 GB, OOM, 20 Ara 2026);
    # CPM_MKLDNN=0 kapatir (sizinti yok, daha hizli). Varsayilan acik = onceki kosularla ayni.
    if os.environ.get("CPM_MKLDNN", "1") == "0":
        torch.backends.mkldnn.enabled = False


def load_split(dataset, seed, cache_dir, holdout=None, scenario_meta=None):
    from feature_extractor import load_dataset, scenario_split, holdout_split
    df = load_dataset(Path(dataset), cache_dir=cache_dir)
    if holdout:
        col, val = holdout.split("=", 1)
        return holdout_split(df, pd.read_csv(scenario_meta), col, val, seed=seed)
    return scenario_split(df, seed=seed)


def tabular_data(split, nbr=None, nbrs=None):
    """nbrs (R1 deney 3): bolme basina ayri komsuluk tablosu (test baska veriden); verilmezse hepsine nbr."""
    from eval_unit import make_units
    from feature_extractor import FEATURE_COLS
    from sklearn.preprocessing import StandardScaler
    from eval_unit import KEY
    us = [make_units(d, FEATURE_COLS) for d in split]
    cols = us[0][1]
    if nbrs is None and nbr is not None:
        nbrs = [nbr] * len(us)
    if nbrs is not None:
        ncols = [c for c in nbrs[0].columns if c.startswith("nb_")]
        us = [(u.merge(nb, on=KEY, how="left").fillna({c: 0.0 for c in ncols}), c_) for (u, c_), nb in zip(us, nbrs)]
        cols = cols + ncols
    sc = StandardScaler().fit(us[0][0][cols].values)
    out = []
    for u, _ in us:
        out.append((sc.transform(u[cols].values), u["label_bin"].values, u[KEY].reset_index(drop=True)))
    return out


def gnn_data(dataset, split, graph, cache_dir, datasets=None):
    """datasets (R1 deney 3): bolme basina veri dizini (test baska veriden); normalizasyon her durumda train'den."""
    import train_eval as te
    from feature_extractor import FEATURE_COLS
    mode, prox = GRAPHS[graph]
    datasets = datasets or [dataset] * len(split)
    seqs = [te.load_gnn_sequences(Path(ds), d["scenario_id"].unique().tolist(), FEATURE_COLS,
                                  edge_mode=mode, proximity_threshold_m=prox, cache_dir=cache_dir) for d, ds in zip(split, datasets)]
    stats = te.normalize_gnn_sequences(seqs[0])
    for s in seqs[1:]:
        te.normalize_gnn_sequences(s, stats=stats)
    return seqs


# ─── Denemeler ────────────────────────────────────────────────────────────────

def _fit_lgbm(cfg, tr, va, seed, threads):
    import lightgbm as lgb
    params = {"objective": "binary", "metric": "binary_logloss", "num_leaves": cfg["num_leaves"],
              "learning_rate": cfg["learning_rate"], "min_child_samples": cfg["min_child_samples"],
              "feature_fraction": cfg["feature_fraction"], "bagging_fraction": cfg["bagging_fraction"],
              "bagging_freq": 5, "lambda_l2": cfg["lambda_l2"], "seed": seed, "verbose": -1, "num_threads": threads}
    m = lgb.train(params, lgb.Dataset(tr[0], label=tr[1]), num_boost_round=cfg["max_rounds"],
                  valid_sets=[lgb.Dataset(va[0], label=va[1])],
                  callbacks=[lgb.early_stopping(cfg["es"], verbose=False), lgb.log_evaluation(-1)])
    return (lambda X: m.predict(X)), {"best_iter": int(m.best_iteration)}


def _fit_xgb(cfg, tr, va, seed, threads):
    import xgboost as xgb
    m = xgb.XGBClassifier(n_estimators=cfg["max_rounds"], learning_rate=cfg["learning_rate"],
                          max_depth=cfg["max_depth"], min_child_weight=cfg["min_child_weight"],
                          subsample=cfg["subsample"], colsample_bytree=cfg["colsample_bytree"],
                          reg_lambda=cfg["reg_lambda"], eval_metric="logloss", early_stopping_rounds=cfg["es"],
                          random_state=seed, n_jobs=threads, tree_method="hist", device="cpu")
    m.fit(tr[0], tr[1], eval_set=[(va[0], va[1])], verbose=False)
    return (lambda X: m.predict_proba(X)[:, 1]), {"best_iter": int(m.best_iteration)}


def run_tabular(family, cfg, split, seed, threads, nbr=None, extra=None):
    """extra (R1 deney 3) = (test_df, test_nbr): ayni model ve olcekleyiciyle ikinci test kumesi; 4. donus degeri."""
    use = family in BASE
    if extra is None:
        tr, va, te_ = tabular_data(split, nbr if use else None)
    else:
        tr, va, te_, te2 = tabular_data(list(split) + [extra[0]], nbrs=[nbr] * 3 + [extra[1]] if use else None)
    fit = _fit_lgbm if BASE.get(family, family) == "lgbm" else _fit_xgb
    pred, info = fit(cfg, tr, va, seed, threads)
    pv, pt = pred(va[0]), pred(te_[0])
    val = va[2].assign(y_true=va[1], p_attack=pv)
    test = te_[2].assign(y_true=te_[1], p_attack=pt)
    info["n_params"] = None
    if extra is not None:
        return val, test, info, te2[2].assign(y_true=te2[1], p_attack=pred(te2[0]))
    return val, test, info


def _lp_rows(model, seqs):
    from gnn_models import predict_windows
    rows = []
    for s in seqs:
        for st, w, yt, _, p in predict_windows(model, s):
            rows.append((s["scenario_id"], st, w, yt, p))
    return pd.DataFrame(rows, columns=["scenario_id", "station_id", "window", "y_true", "p_attack"])


def run_lp(cfg, dataset, split, seed, cache_dir, extra=None):
    """extra (R1 deney 3) = (test_dataset, test_df): ayni modelle ikinci test kumesi; 4. donus degeri."""
    import torch
    from gnn_models import LocalTemporalPreservingGNNModel, train_gnn
    if extra is None:
        tr, va, te_ = gnn_data(dataset, split, cfg["graph"], cache_dir)
    else:
        tr, va, te_, te2 = gnn_data(dataset, list(split) + [extra[1]], cfg["graph"], cache_dir,
                                    datasets=[dataset] * 3 + [extra[0]])
    torch.manual_seed(seed)
    in_ch = tr[0]["snapshots"][0].x.shape[1]
    edge_dim = next((s.edge_attr.shape[1] for q in tr for s in q["snapshots"]
                     if getattr(s, "edge_attr", None) is not None and s.edge_attr.numel() > 0), 4)
    model = LocalTemporalPreservingGNNModel(in_channels=in_ch, recurrent_dim=cfg["hidden"], edge_dim=edge_dim,
                                            dropout=cfg["dropout"], heads=cfg["heads"], gat_layers=cfg["gat_layers"],
                                            variant=cfg.get("variant", "full"), conv=cfg.get("conv", "gatv2"))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  LP {cfg}: {n_params:,} parametre", flush=True)
    model = train_gnn(model, tr, epochs=cfg["max_epochs"], lr=cfg["lr"], val_sequences=va, patience=cfg["patience"],
                      unit="window", weight_decay=cfg["weight_decay"], batch_size=cfg["batch_size"],
                      sched=cfg["sched"], shuffle_seed=seed)
    from gnn_models import GNN_CFG
    out = (_lp_rows(model, va), _lp_rows(model, te_), {"n_params": int(n_params), "gnn_window": GNN_CFG["window"]})
    return out + (_lp_rows(model, te2),) if extra is not None else out


def trial_path(out, family, seed, k):
    return Path(out) / family / f"s{seed}" / f"t{k:02d}"


def run_trial(family, seed, k, dataset, out, cache_dir, threads, cfgs):
    cfg = cfgs[family][k]
    base = trial_path(out, family, seed, k)
    base.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    split = load_split(dataset, seed, cache_dir)
    if family == "lp":
        val, test, info = run_lp(cfg, dataset, split, seed, cache_dir)
    else:
        nbr = None
        if family in BASE:
            from nbr_features import nbr_table
            nbr = nbr_table(Path(dataset), cache_dir)
        val, test, info = run_tabular(family, cfg, split, seed, threads, nbr)
    thr, vf1 = best_threshold(val["y_true"].values, val["p_attack"].values)
    res = {"family": family, "seed": seed, "trial": k, "config": cfg, "val_F1": vf1, "threshold": thr,
           "val_F1_at_0.5": float(f1_score(val["y_true"], (val["p_attack"] >= 0.5).astype(int), zero_division=0)),
           "n_val_units": len(val), "secs": round(time.time() - t0, 1), **info}
    test.to_csv(base.with_suffix(".test.csv.gz"), index=False)       # secim bunu ACMAZ
    tmp = base.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(base.with_suffix(".json"))                            # json = deneme bitti isareti
    print(f"[{family} s{seed} t{k:02d}] val_F1={vf1:.4f} thr={thr:.3f} ({res['secs']:.0f}s)", flush=True)
    return res


def task_list(families, k):
    # deneme dis dongu, tohum ic: on ek kesilirse her tohum ayni K' denemeye sahip olur
    return [(f, s, t) for t in range(k) for f in families for s in SEEDS]


def _claim(out, task):
    d = Path(out) / "claims"
    d.mkdir(parents=True, exist_ok=True)
    c = d / "{}_s{}_t{:02d}".format(*task)
    try:
        fd = os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            pid = int(c.read_text().split()[0])
            os.kill(pid, 0)
            return False                                              # canli sahibi var
        except (ValueError, ProcessLookupError, IndexError):
            c.unlink(missing_ok=True)                                 # olu sahip: yeniden dene
            return _claim(out, task)
        except PermissionError:
            return False
    os.write(fd, f"{os.getpid()} {os.uname().nodename}\n".encode())
    os.close(fd)
    return True


def worker(a):
    _setup(a.threads)
    cache_dir = Path(a.cache_dir) if a.cache_dir else Path.home() / ".cache" / "cpmbench"
    cfgs = {f: sample_configs(f, a.k) for f in FAMILIES}
    for task in task_list(a.families, a.k):
        if trial_path(a.out, *task).with_suffix(".json").exists() or not _claim(a.out, task):
            continue
        try:
            run_trial(*task, a.dataset, a.out, cache_dir, a.threads, cfgs)
        except Exception as e:                                        # deneme hatasi kaydedilir, isci devam eder
            import traceback
            p = trial_path(a.out, *task).with_suffix(".err")
            p.write_text(traceback.format_exc())
            print(f"[{task}] HATA: {e}", flush=True)
    print(f"[worker {a.name}] bitti", flush=True)


def prep(a):
    _setup(a.threads)
    import train_eval as te
    from feature_extractor import load_dataset, FEATURE_COLS
    cache_dir = Path(a.cache_dir) if a.cache_dir else Path.home() / ".cache" / "cpmbench"
    te._EXTRACT_WORKERS["n"] = a.workers
    sids = sorted(load_dataset(Path(a.dataset), cache_dir=cache_dir, workers=a.workers)["scenario_id"].unique())
    for g, (mode, prox) in GRAPHS.items():
        if a.graphs and g not in a.graphs:
            continue
        t0 = time.time()
        te.load_gnn_sequences(Path(a.dataset), sids, FEATURE_COLS, edge_mode=mode, proximity_threshold_m=prox,
                              cache_dir=cache_dir)
        print(f"{g}: {len(sids)} senaryo ({time.time()-t0:.0f}s)", flush=True)


def ablate(a):
    """Secimden SONRA: secilen LP yapilandirmasi, tek degisiklikle (varyant ya da graf). Seçime geri beslenmez;
    kazancin graftan mi egitim ayarindan mi geldigini ayirmak icin. Esik secilen denemeninki gibi val'de yeniden secilir."""
    _setup(a.threads)
    cache_dir = Path(a.cache_dir) if a.cache_dir else Path.home() / ".cache" / "cpmbench"
    sel = json.loads((Path(a.out) / "secim.json").read_text())["secim"][f"lp_s{a.seed}"]
    cfg = dict(sel["config"])
    if a.variant:
        cfg["variant"] = a.variant
    if a.graph:
        cfg["graph"] = a.graph
    tag = f"{a.variant or 'full'}_{cfg['graph']}"
    base = Path(a.out) / "ablasyon" / f"s{a.seed}" / tag
    base.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    split = load_split(a.dataset, a.seed, cache_dir)
    val, test, info = run_lp(cfg, a.dataset, split, a.seed, cache_dir)
    thr, vf1 = best_threshold(val["y_true"].values, val["p_attack"].values)
    test["y_pred"] = (test["p_attack"] >= thr).astype(int)
    test.to_csv(base.with_suffix(".test.csv.gz"), index=False)
    res = {"seed": a.seed, "tag": tag, "config": cfg, "val_F1": vf1, "threshold": thr,
           "test_F1": float(f1_score(test["y_true"], test["y_pred"], zero_division=0)),
           "secs": round(time.time() - t0, 1), **info}
    base.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print(res, flush=True)


def rerun(a):
    """Secimden SONRA, baska veride (or. Y4 v3_t3fix): her tohumun secilen yapilandirmasi (`--tune-out`/secim.json), yeniden
    ayar yok. Cikti ana secimle ayni duzende (`sel/s<tohum>/pred_units_<aile>_ayarli.csv.gz`) -> e9_sig.py dogrudan calisir."""
    _setup(a.threads)
    cache_dir = Path(a.cache_dir) if a.cache_dir else Path.home() / ".cache" / "cpmbench"
    sel = json.loads((Path(a.tune_out) / "secim.json").read_text())["secim"][f"{a.family}_s{a.seed}"]
    cfg = sel["config"]
    rd = Path(a.out) / "sel" / f"s{a.seed}"
    js = rd / f"{a.family}.json"
    if js.exists():
        return
    rd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    split = load_split(a.dataset, a.seed, cache_dir)
    if a.family == "lp":
        val, test, info = run_lp(cfg, a.dataset, split, a.seed, cache_dir)
    else:
        nbr = None
        if a.family in BASE:
            from nbr_features import nbr_table
            nbr = nbr_table(Path(a.dataset), cache_dir)
        val, test, info = run_tabular(a.family, cfg, split, a.seed, a.threads, nbr)
    thr, vf1 = best_threshold(val["y_true"].values, val["p_attack"].values)
    test["y_pred"] = (test["p_attack"] >= thr).astype(int)
    test.to_csv(rd / f"pred_units_{FAMILY_NAME[a.family]}_ayarli.csv.gz", index=False)
    res = {"family": a.family, "seed": a.seed, "trial": sel["trial"], "val_F1": vf1, "threshold": thr,
           "test_F1": float(f1_score(test["y_true"], test["y_pred"], zero_division=0)), "n_test_units": len(test),
           "secs": round(time.time() - t0, 1), **info}
    if os.environ.get("CPM_ACC_RESID", "abs") != "abs":
        res["acc_resid"] = os.environ["CPM_ACC_RESID"]
    js.write_text(json.dumps(res, indent=1))
    print(res, flush=True)


def consensus_trial(out, family):
    """E8 icin tek yapilandirma: 5 tohumun val F1 ortalamasi en yuksek deneme (yalniz val)."""
    d = pd.read_csv(Path(out) / "denemeler.csv")
    d = d[d["family"] == family]
    m = d.groupby("trial")["val_F1"].mean()
    return int(m.idxmax()), float(m.max())


def e8(a):
    """E8 (genelleme/varyant veri) ayarli yapilandirmayla: deneme = uzlasi (val ortalamasi). Esik bu kosunun val'inde."""
    _setup(a.threads)
    cache_dir = Path(a.cache_dir) if a.cache_dir else Path.home() / ".cache" / "cpmbench"
    k, vbar = consensus_trial(a.tune_out, a.family)
    cfg = sample_configs(a.family)[k]
    base = Path(a.out) / a.name / a.family
    if base.with_suffix(".json").exists():
        return
    base.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    split = load_split(a.dataset, a.seed, cache_dir, a.holdout, a.scenario_meta)
    extra = None
    if a.test_dataset:
        # R1 deney 3 (docs/R1_fren_uyum.md): egitim, val ve esik --dataset'ten; yalniz test bolmesi --test-dataset'ten. Ayni senaryo
        # kimlikleri ve ayni tohum -> ayni bolme (kontrol edilir). Eski test de ayni modelle yazilir (eslestirilmis fark icin).
        split2 = load_split(a.test_dataset, a.seed, cache_dir, a.holdout, a.scenario_meta)
        for d1, d2 in zip(split, split2):
            assert set(d1["scenario_id"]) == set(d2["scenario_id"]), "test verisinin bolmesi farkli (senaryo kimlikleri ayni olmali)"
        extra = split2[2]
    if a.family == "lp":
        r = run_lp(cfg, a.dataset, split, a.seed, cache_dir, extra=None if extra is None else (a.test_dataset, extra))
    else:
        nbr = nbr2 = None
        if a.family in BASE:
            from nbr_features import nbr_table
            nbr = nbr_table(Path(a.dataset), cache_dir)
            nbr2 = nbr_table(Path(a.test_dataset), cache_dir) if extra is not None else None
        r = run_tabular(a.family, cfg, split, a.seed, a.threads, nbr, extra=None if extra is None else (extra, nbr2))
    val, test, info = r[:3]
    thr, vf1 = best_threshold(val["y_true"].values, val["p_attack"].values)
    test["y_pred"] = (test["p_attack"] >= thr).astype(int)
    old = None
    if extra is not None:
        old, test = test, r[3]
        test["y_pred"] = (test["p_attack"] >= thr).astype(int)
        old.to_csv(base.parent / f"pred_units_{FAMILY_NAME[a.family]}_eski.csv.gz", index=False)
        assert set(old["scenario_id"]) == set(test["scenario_id"])
    test.to_csv(base.parent / f"pred_units_{FAMILY_NAME[a.family]}.csv.gz", index=False)
    res = {"name": a.name, "family": a.family, "trial": k, "mean_val_F1_tuning": vbar, "val_F1": vf1, "threshold": thr,
           "test_F1": float(f1_score(test["y_true"], test["y_pred"], zero_division=0)), "n_test_units": len(test),
           "secs": round(time.time() - t0, 1), **info}
    if old is not None:
        res.update(test_dataset=str(a.test_dataset), train_dataset=str(a.dataset),
                   test_F1_eski=float(f1_score(old["y_true"], old["y_pred"], zero_division=0)), n_test_units_eski=len(old))
    base.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print(res, flush=True)


# ─── Secim ────────────────────────────────────────────────────────────────────

FAMILY_NAME = {"lp": "LP-GNN", "lgbm": "LightGBM", "xgb": "XGBoost", "lgbm_nbr": "LightGBM+komsu",
               "xgb_nbr": "XGBoost+komsu"}


def select(a):
    """1) Yalniz val JSON'lari -> secim.json (diske yazilir). 2) Secilen denemelerin test dosyalari -> birim tahmin dokumu."""
    out = Path(a.out)
    rows = []
    for f in FAMILIES:
        for s in SEEDS:
            for p in sorted((out / f / f"s{s}").glob("t*.json")):
                rows.append(json.loads(p.read_text()))
    trials = pd.DataFrame(rows)
    # esit butce: her (aile, tohum) icin ortak tamamlanmis on ek K' (deneme 0..K'-1)
    done = trials.groupby(["family", "seed"])["trial"].apply(set)
    kp = 0
    fams = sorted(trials["family"].unique())
    while all(kp in v for v in done.values) and len(done) == len(fams) * len(SEEDS):
        kp += 1
    trials = trials[trials["trial"] < kp]
    sel = {}
    for (f, s), g in trials.groupby(["family", "seed"]):
        g = g.assign(np_=g["n_params"].fillna(0)).sort_values(["val_F1", "np_", "trial"],
                                                              ascending=[False, True, True])
        b = g.iloc[0]
        sel[f"{f}_s{s}"] = {"family": f, "seed": int(s), "trial": int(b["trial"]), "val_F1": float(b["val_F1"]),
                            "threshold": float(b["threshold"]), "config": b["config"],
                            "default_val_F1": float(g[g["trial"] == 0]["val_F1"].iloc[0])}
    (out / "secim.json").write_text(json.dumps({"K_esit": kp, "secim": sel}, indent=1, default=float))
    trials.drop(columns=["config"]).to_csv(out / "denemeler.csv", index=False)
    print(f"secim yazildi (K' = {kp}); simdi test dosyalari aciliyor", flush=True)
    # --- test (yalniz secilen + varsayilan deneme 0 @ 0.5) ---
    res = []
    for key, v in sel.items():
        f, s = v["family"], v["seed"]
        rd = out / "sel" / f"s{s}"
        rd.mkdir(parents=True, exist_ok=True)
        for tag, k, thr in (("ayarli", v["trial"], v["threshold"]), ("varsayilan", 0, 0.5)):
            d = pd.read_csv(trial_path(out, f, s, k).with_suffix(".test.csv.gz"))
            d["y_pred"] = (d["p_attack"] >= thr).astype(int)
            name = f"{FAMILY_NAME[f]}_{tag}"
            d.to_csv(rd / f"pred_units_{name}.csv.gz", index=False)
            res.append({"model": name, "seed": s, "trial": k, "threshold": thr,
                        "test_F1": f1_score(d["y_true"], d["y_pred"], zero_division=0),
                        "val_F1": v["val_F1"] if tag == "ayarli" else v["default_val_F1"]})
    r = pd.DataFrame(res)
    r.to_csv(out / "test_secilen.csv", index=False)
    agg = r.groupby("model")[["val_F1", "test_F1"]].agg(["mean", "std"]).round(4)
    agg.to_csv(out / "test_ozet.csv")
    print(agg.to_string())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("configs"); c.add_argument("--family", choices=FAMILIES, required=True)
    c.add_argument("--k", type=int, default=K_DEFAULT)
    w = sub.add_parser("worker")
    w.add_argument("--dataset", required=True); w.add_argument("--out", required=True)
    w.add_argument("--families", nargs="+", default=["lp"], choices=FAMILIES)
    w.add_argument("--k", type=int, default=K_DEFAULT); w.add_argument("--threads", type=int, default=4)
    w.add_argument("--cache-dir", default=None); w.add_argument("--name", default="w")
    w.add_argument("--only", default=None, help="hata ayiklama: 'aile,tohum,deneme' tek deneme")
    pr = sub.add_parser("prep")
    pr.add_argument("--dataset", required=True); pr.add_argument("--workers", type=int, default=32)
    pr.add_argument("--threads", type=int, default=4); pr.add_argument("--cache-dir", default=None)
    pr.add_argument("--graphs", nargs="+", default=None, choices=list(GRAPHS), help="yalniz bu graflar (varsayilan hepsi)")
    s = sub.add_parser("select"); s.add_argument("--out", required=True)
    e = sub.add_parser("e8")
    e.add_argument("--dataset", required=True); e.add_argument("--out", required=True)
    e.add_argument("--tune-out", required=True, help="tarama dizini (denemeler.csv)")
    e.add_argument("--family", choices=FAMILIES, required=True); e.add_argument("--name", required=True)
    e.add_argument("--holdout", default=None); e.add_argument("--scenario-meta", default=None)
    e.add_argument("--seed", type=int, default=42); e.add_argument("--threads", type=int, default=8)
    e.add_argument("--cache-dir", default=None)
    e.add_argument("--test-dataset", default=None, help="R1 deney 3: yalniz test bolmesi bu veriden (ayni senaryo kimlikleri)")
    rr = sub.add_parser("rerun")
    rr.add_argument("--dataset", required=True); rr.add_argument("--out", required=True)
    rr.add_argument("--tune-out", required=True, help="secim.json dizini")
    rr.add_argument("--family", choices=FAMILIES, required=True); rr.add_argument("--seed", type=int, required=True)
    rr.add_argument("--threads", type=int, default=8); rr.add_argument("--cache-dir", default=None)
    ab = sub.add_parser("ablate")
    ab.add_argument("--dataset", required=True); ab.add_argument("--out", required=True)
    ab.add_argument("--seed", type=int, required=True); ab.add_argument("--variant", default=None)
    ab.add_argument("--graph", default=None, choices=list(GRAPHS)); ab.add_argument("--threads", type=int, default=8)
    ab.add_argument("--cache-dir", default=None)
    a = p.parse_args(argv)
    if a.cmd == "configs":
        for i, c in enumerate(sample_configs(a.family, a.k)):
            print(i, c)
    elif a.cmd == "worker":
        if a.only:
            f, s_, k = a.only.split(",")
            _setup(a.threads)
            cache_dir = Path(a.cache_dir) if a.cache_dir else Path.home() / ".cache" / "cpmbench"
            run_trial(f, int(s_), int(k), a.dataset, a.out, cache_dir, a.threads,
                      {f_: sample_configs(f_, a.k) for f_ in FAMILIES})
        else:
            worker(a)
    elif a.cmd == "prep":
        prep(a)
    elif a.cmd == "select":
        select(a)
    elif a.cmd == "e8":
        e8(a)
    elif a.cmd == "ablate":
        ablate(a)
    elif a.cmd == "rerun":
        rerun(a)


if __name__ == "__main__":
    main()
