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
import contextlib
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
    from world_frame import set_matching
    from feature_extractor import set_feature_set
    from gnn_models import set_gnn_window
    set_matching("deployable", 4.0)
    set_feature_set("plaus")
    # E10.2: GNN pencere modu ortam degiskeniyle (varsayilan eski "tick"); onbellek anahtarina ve sonuc json'una girer
    set_gnn_window(os.environ.get("CPM_GNN_WINDOW", "tick"))
    import torch
    torch.set_num_threads(threads)


SPLIT_PLAN = {"path": None}       # --split-plan: sensor_plan `attacks` ciktisi -> sinif x oran icinde katmanli bolme; None = eski


def load_split(dataset, seed, cache_dir, holdout=None, scenario_meta=None):
    from feature_extractor import load_dataset, scenario_split, holdout_split
    df = load_dataset(Path(dataset), cache_dir=cache_dir)
    if holdout:
        col, val = holdout.split("=", 1)
        return holdout_split(df, pd.read_csv(scenario_meta), col, val, seed=seed)
    strata = None
    if SPLIT_PLAN["path"]:
        from sensor_plan import read_csv, strata_of
        strata = strata_of(read_csv(SPLIT_PLAN["path"]))
    split = scenario_split(df, seed=seed, strata=strata)
    mixed = Path(dataset) / "mixed.csv"                # sensor_pipeline.py mix: kosullar bu bolmeye gore atandi
    if mixed.exists():
        want = pd.read_csv(mixed)
        for name, d in zip(("train", "val", "test"), split):
            if set(want.scenario_id[want.split == name]) != set(d["scenario_id"]):
                raise ValueError(f"{dataset}: kosul atamasinin {name} bolmesi s{seed} bolmesiyle ayni degil (--split-plan ve tohumu denetle)")
    return split


def load_test_sets(specs, split, cache_dir):
    """["ad=dizin", ...] -> [(ad, dizin, df)]: ayni test senaryolari baska dizinlerden (kosul basina). Egitim, olcekleme ve esik bunlari gormez."""
    from feature_extractor import load_dataset
    want, out = set(split[2]["scenario_id"]), []
    for s in specs or ():
        name, d = s.split("=", 1)
        df = load_dataset(Path(d), cache_dir=cache_dir)
        df = df[df["scenario_id"].isin(want)].copy()
        if set(df["scenario_id"]) != want:
            raise ValueError(f"{d}: {len(want - set(df['scenario_id']))} test senaryosu yok")
        out.append((name, d, df))
    return out


def _finish(path, res):
    """Sonuc json'u atomik yazilir (json = kosu bitti isareti)."""
    from ckpt import atomic_write
    if SPLIT_PLAN["path"]:
        res["split_plan"] = str(SPLIT_PLAN["path"])
    atomic_write(path, lambda f: f.write(json.dumps(res, indent=1).encode()))


def _ckpt(base, family):
    """LP: kontrol noktasi + kilit + sinyal. GBM dakikalar surer, kayit kullanmaz: sinyal sureci hemen durdurur, deneme bastan kosar."""
    if family != "lp":
        return contextlib.nullcontext()
    from ckpt import Checkpoint
    return Checkpoint(base.with_suffix(".ckpt"))


def _secs(t0, ck):
    """Onceki parcalar dahil sure."""
    return round((ck.elapsed if ck is not None else 0.0) + time.time() - t0, 1)


def tabular_data(split, nbr=None):
    """nbr: None, tek tablo, ya da bolme parcasi basina tablo listesi."""
    from eval_unit import make_units
    from feature_extractor import FEATURE_COLS
    from sklearn.preprocessing import StandardScaler
    from eval_unit import KEY
    us = [make_units(d, FEATURE_COLS) for d in split]
    cols = us[0][1]
    if nbr is not None:
        nbrs = nbr if isinstance(nbr, list) else [nbr] * len(us)
        ncols = [c for c in nbrs[0].columns if c.startswith("nb_")]
        us = [(u.merge(t, on=KEY, how="left").fillna({c: 0.0 for c in ncols}), c_) for (u, c_), t in zip(us, nbrs)]
        cols = cols + ncols
    sc = StandardScaler().fit(us[0][0][cols].values)
    out = []
    for u, _ in us:
        out.append((sc.transform(u[cols].values), u["label_bin"].values, u[KEY].reset_index(drop=True)))
    return out


def gnn_data(dataset, split, graph, cache_dir, more=()):
    import train_eval as te
    from feature_extractor import FEATURE_COLS
    mode, prox = GRAPHS[graph]
    parts = [(dataset, d) for d in split] + [(p, d) for _, p, d in more]
    seqs = [te.load_gnn_sequences(Path(p), d["scenario_id"].unique().tolist(), FEATURE_COLS,
                                  edge_mode=mode, proximity_threshold_m=prox, cache_dir=cache_dir) for p, d in parts]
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


def run_tabular(family, cfg, split, seed, threads, nbr=None, more=()):
    """more: load_test_sets ciktisi; tahminleri info["more"] = {ad: tablo}."""
    tr, va, te_, *ex = tabular_data([*split, *(d for *_, d in more)], nbr if family in BASE else None)
    fit = _fit_lgbm if BASE.get(family, family) == "lgbm" else _fit_xgb
    pred, info = fit(cfg, tr, va, seed, threads)
    pv, pt = pred(va[0]), pred(te_[0])
    val = va[2].assign(y_true=va[1], p_attack=pv)
    test = te_[2].assign(y_true=te_[1], p_attack=pt)
    info["n_params"] = None
    if more:
        info["more"] = {name: u[2].assign(y_true=u[1], p_attack=pred(u[0])) for (name, *_), u in zip(more, ex)}
    return val, test, info


def _lp_rows(model, seqs):
    from gnn_models import predict_windows
    rows = []
    for s in seqs:
        for st, w, yt, _, p in predict_windows(model, s):
            rows.append((s["scenario_id"], st, w, yt, p))
    return pd.DataFrame(rows, columns=["scenario_id", "station_id", "window", "y_true", "p_attack"])


def run_lp(cfg, dataset, split, seed, cache_dir, ckpt=None, more=()):
    import torch
    from gnn_models import LocalTemporalPreservingGNNModel, train_gnn
    tr, va, te_, *ex = gnn_data(dataset, split, cfg["graph"], cache_dir, more)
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
                      sched=cfg["sched"], shuffle_seed=seed, ckpt=ckpt)
    from gnn_models import GNN_CFG
    info = {"n_params": int(n_params), "gnn_window": GNN_CFG["window"]}
    if ckpt is not None and ckpt.resumes:
        info["resumes"] = ckpt.resumes
    if more:
        info["more"] = {name: _lp_rows(model, s) for (name, *_), s in zip(more, ex)}
    return _lp_rows(model, va), _lp_rows(model, te_), info


def trial_path(out, family, seed, k):
    return Path(out) / family / f"s{seed}" / f"t{k:02d}"


def run_trial(family, seed, k, dataset, out, cache_dir, threads, cfgs):
    base = trial_path(out, family, seed, k)
    base.parent.mkdir(parents=True, exist_ok=True)
    with _ckpt(base, family) as ck:
        return _run_trial(family, seed, k, dataset, base, cache_dir, threads, cfgs[family][k], ck)


def _run_trial(family, seed, k, dataset, base, cache_dir, threads, cfg, ck):
    t0 = time.time()
    split = load_split(dataset, seed, cache_dir)
    if family == "lp":
        val, test, info = run_lp(cfg, dataset, split, seed, cache_dir, ck)
    else:
        nbr = None
        if family in BASE:
            from nbr_features import nbr_table
            nbr = nbr_table(Path(dataset), cache_dir)
        val, test, info = run_tabular(family, cfg, split, seed, threads, nbr)
    thr, vf1 = best_threshold(val["y_true"].values, val["p_attack"].values)
    res = {"family": family, "seed": seed, "trial": k, "config": cfg, "val_F1": vf1, "threshold": thr,
           "val_F1_at_0.5": float(f1_score(val["y_true"], (val["p_attack"] >= 0.5).astype(int), zero_division=0)),
           "n_val_units": len(val), "secs": _secs(t0, ck), **info}
    test.to_csv(base.with_suffix(".test.csv.gz"), index=False)       # secim bunu ACMAZ
    _finish(base.with_suffix(".json"), res)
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
        except SystemExit:                                            # sinyalle durdu: sahiplik birakilir, ayni komut surdurur
            (Path(a.out) / "claims" / "{}_s{}_t{:02d}".format(*task)).unlink(missing_ok=True)
            raise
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
    sids = sorted(load_dataset(Path(a.dataset), cache_dir=cache_dir)["scenario_id"].unique())
    for g, (mode, prox) in GRAPHS.items():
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
    if base.with_suffix(".json").exists():
        print(f"{base}: zaten bitmis, atlandi", flush=True)
        return
    base.parent.mkdir(parents=True, exist_ok=True)
    with _ckpt(base, "lp") as ck:
        _ablate_locked(a, cfg, tag, base, cache_dir, ck)


def _ablate_locked(a, cfg, tag, base, cache_dir, ck):
    t0 = time.time()
    split = load_split(a.dataset, a.seed, cache_dir)
    val, test, info = run_lp(cfg, a.dataset, split, a.seed, cache_dir, ck)
    thr, vf1 = best_threshold(val["y_true"].values, val["p_attack"].values)
    test["y_pred"] = (test["p_attack"] >= thr).astype(int)
    test.to_csv(base.with_suffix(".test.csv.gz"), index=False)
    res = {"seed": a.seed, "tag": tag, "config": cfg, "val_F1": vf1, "threshold": thr,
           "test_F1": float(f1_score(test["y_true"], test["y_pred"], zero_division=0)),
           "secs": _secs(t0, ck), **info}
    _finish(base.with_suffix(".json"), res)
    print(res, flush=True)


def rerun(a):
    """Secimden SONRA, baska veride (or. Y4 v3_t3fix): her tohumun secilen yapilandirmasi (`--tune-out`/secim.json), yeniden
    ayar yok. Cikti ana secimle ayni duzende (`sel/s<tohum>/pred_units_<aile>_ayarli.csv.gz`) -> e9_sig.py dogrudan calisir.
    `--test-sets day=DIZIN night=DIZIN ...`: ayni egitilmis model ve ayni esik, test senaryolarinin her kosuldaki kaydinda; cikti ayni duzende
    `<out>/<ad>/sel/...` altinda (e9_sig.py --root <out>/<ad>)."""
    _setup(a.threads)
    cache_dir = Path(a.cache_dir) if a.cache_dir else Path.home() / ".cache" / "cpmbench"
    sel = json.loads((Path(a.tune_out) / "secim.json").read_text())["secim"][f"{a.family}_s{a.seed}"]
    cfg = sel["config"]
    rd = Path(a.out) / "sel" / f"s{a.seed}"
    js = rd / f"{a.family}.json"
    if js.exists():
        return
    from ckpt import Checkpoint
    with Checkpoint(rd / f"{a.family}.ckpt") as ck:                  # kilit + sinyal; biten kosu atlanir
        if not js.exists():
            _rerun_locked(a, cfg, sel, rd, js, cache_dir, ck)


def _rerun_locked(a, cfg, sel, rd, js, cache_dir, ck):
    t0 = time.time()
    split = load_split(a.dataset, a.seed, cache_dir)
    more = load_test_sets(a.test_sets, split, cache_dir)
    if a.family == "lp":
        val, test, info = run_lp(cfg, a.dataset, split, a.seed, cache_dir, ck, more)
    else:
        nbr = None
        if a.family in BASE:
            from nbr_features import nbr_table
            nbr = [nbr_table(Path(a.dataset), cache_dir)] * 3 + [nbr_table(Path(d), cache_dir) for _, d, _ in more]
        val, test, info = run_tabular(a.family, cfg, split, a.seed, a.threads, nbr, more)
    thr, vf1 = best_threshold(val["y_true"].values, val["p_attack"].values)
    name = f"pred_units_{FAMILY_NAME[a.family]}_ayarli.csv.gz"
    extra = info.pop("more", {})
    if extra:
        info["test_sets"] = {}
    for c, t in extra.items():
        t["y_pred"] = (t["p_attack"] >= thr).astype(int)
        d = Path(a.out) / c / "sel" / f"s{a.seed}"
        d.mkdir(parents=True, exist_ok=True)
        t.to_csv(d / name, index=False)
        info["test_sets"][c] = {"test_F1": float(f1_score(t["y_true"], t["y_pred"], zero_division=0)), "n_test_units": len(t)}
    test["y_pred"] = (test["p_attack"] >= thr).astype(int)
    test.to_csv(rd / name, index=False)
    res = {"family": a.family, "seed": a.seed, "trial": sel["trial"], "val_F1": vf1, "threshold": thr,
           "test_F1": float(f1_score(test["y_true"], test["y_pred"], zero_division=0)), "n_test_units": len(test),
           "secs": _secs(t0, ck), **info}
    _finish(js, res)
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
    with _ckpt(base, a.family) as ck:
        _e8_locked(a, cfg, k, vbar, base, cache_dir, ck)


def _e8_locked(a, cfg, k, vbar, base, cache_dir, ck):
    t0 = time.time()
    split = load_split(a.dataset, a.seed, cache_dir, a.holdout, a.scenario_meta)
    if a.family == "lp":
        val, test, info = run_lp(cfg, a.dataset, split, a.seed, cache_dir, ck)
    else:
        nbr = None
        if a.family in BASE:
            from nbr_features import nbr_table
            nbr = nbr_table(Path(a.dataset), cache_dir)
        val, test, info = run_tabular(a.family, cfg, split, a.seed, a.threads, nbr)
    thr, vf1 = best_threshold(val["y_true"].values, val["p_attack"].values)
    test["y_pred"] = (test["p_attack"] >= thr).astype(int)
    test.to_csv(base.parent / f"pred_units_{FAMILY_NAME[a.family]}.csv.gz", index=False)
    res = {"name": a.name, "family": a.family, "trial": k, "mean_val_F1_tuning": vbar, "val_F1": vf1, "threshold": thr,
           "test_F1": float(f1_score(test["y_true"], test["y_pred"], zero_division=0)), "n_test_units": len(test),
           "secs": _secs(t0, ck), **info}
    _finish(base.with_suffix(".json"), res)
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
    s = sub.add_parser("select"); s.add_argument("--out", required=True)
    e = sub.add_parser("e8")
    e.add_argument("--dataset", required=True); e.add_argument("--out", required=True)
    e.add_argument("--tune-out", required=True, help="tarama dizini (denemeler.csv)")
    e.add_argument("--family", choices=FAMILIES, required=True); e.add_argument("--name", required=True)
    e.add_argument("--holdout", default=None); e.add_argument("--scenario-meta", default=None)
    e.add_argument("--seed", type=int, default=42); e.add_argument("--threads", type=int, default=8)
    e.add_argument("--cache-dir", default=None)
    rr = sub.add_parser("rerun")
    rr.add_argument("--dataset", required=True); rr.add_argument("--out", required=True)
    rr.add_argument("--tune-out", required=True, help="secim.json dizini")
    rr.add_argument("--family", choices=FAMILIES, required=True); rr.add_argument("--seed", type=int, required=True)
    rr.add_argument("--threads", type=int, default=8); rr.add_argument("--cache-dir", default=None)
    rr.add_argument("--test-sets", nargs="+", default=None, metavar="AD=DIZIN",
                    help="ayni modeli bu dizinlerin test senaryolarinda da puanla (kosul basina); +komsu ve lp icin once prep")
    ab = sub.add_parser("ablate")
    ab.add_argument("--dataset", required=True); ab.add_argument("--out", required=True)
    ab.add_argument("--seed", type=int, required=True); ab.add_argument("--variant", default=None)
    ab.add_argument("--graph", default=None, choices=list(GRAPHS)); ab.add_argument("--threads", type=int, default=8)
    ab.add_argument("--cache-dir", default=None)
    for q in (w, e, rr, ab):
        q.add_argument("--split-plan", default=None, help="sensor_plan attacks CSV'si: katmanli bolme (varsayilan: eski rastgele bolme)")
    a = p.parse_args(argv)
    SPLIT_PLAN["path"] = getattr(a, "split_plan", None)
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
