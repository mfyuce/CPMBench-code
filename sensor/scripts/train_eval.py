"""
CPMBench — Table 3 model egitimi ve degerlendirmesi.

Modeller:
  1. Mahalanobis distance (unsupervised baseline)
  2. Random Forest
  3. LightGBM
  4. XGBoost
  5. TabNet
  6. EvolveGCNO
  7. TGN (Temporal Graph Network)

Cikti:
  results/table3.csv         — makine-okunur metrikler
  results/table3_latex.txt   — LaTeX tablosu icin
  results/per_attack_f1.csv  — saldiri tipine gore F1

Kullanim:
  python train_eval.py --dataset /path/to/dataset --output /path/to/results
  # Docker:
  docker run --gpus all -v /data:/workspace/data -v /out:/workspace/results cpmbench
"""

import argparse
import hashlib
import json
import os
import pickle
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.covariance import EmpiricalCovariance
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, f1_score, precision_score, recall_score, roc_auc_score,
    matthews_corrcoef,
)
from sklearn.preprocessing import StandardScaler
# Tabular boosters are optional: a GNN-only run (--only-model / --skip-tabular) must
# not require lightgbm/xgboost/tabnet (e.g. the remote local_preserving box).
try:
    import lightgbm as lgb
except ImportError:
    lgb = None
try:
    import xgboost as xgb
except ImportError:
    xgb = None
try:
    from pytorch_tabnet.tab_model import TabNetClassifier
except ImportError:
    TabNetClassifier = None
import torch

from world_frame import matching_tag, set_matching
from eval_unit import KEY, make_units, per_attack_unit_f1
from feature_extractor import set_feature_set
from feature_extractor import (
    ATTACK_TYPES, FEATURE_COLS, load_dataset, scenario_split, holdout_split,
)
from gnn_models import (
    EvolveGCNModel, EvolveGCNHImprovedModel, EvolveGCNHWideResidModel, TGNModel,
    LocalTemporalPreservingGNNModel,
    build_scenario_graph_sequence, eval_gnn, train_gnn, DEVICE, EDGE_FEATURE_DIM,
    set_gnn_window, gnn_cfg_tag,
)


def parse_args():
    p = argparse.ArgumentParser(description="CPMBench ML benchmark")
    p.add_argument("--dataset", required=True, help="dataset/ klasoru")
    p.add_argument("--output", default="results", help="Cikti klasoru")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gnn-epochs", type=int, default=40)
    p.add_argument("--tabnet-epochs", type=int, default=100)
    p.add_argument("--skip-gnn", action="store_true",
                   help="GNN modellerini atla (GPU yoksa hizlandirmak icin)")
    p.add_argument("--only-model", type=str, default=None,
                   choices=["evolvegcn_hi", "evolvegcn_wideresid", "local_preserving"],
                   help="Sadece tek model. 'evolvegcn_hi' = paper'ın EvolveGCN-H-Improved'i; "
                        "'evolvegcn_wideresid' = enhanced EvolveHWideResid (wide proj + residual "
                        "head; proj = --recurrent-dim, 32 önerilir); 'local_preserving' = "
                        "LocalTemporalPreservingGNN (per-node GRUCell + GATv2 edge-attn + concat; "
                        "hidden = --recurrent-dim, 32 önerilir; edge_attr şart, PHASE G-LP). "
                        "Tabular + diger GNN'ler skip. Output: table3_<model>.csv")
    p.add_argument("--max-files", type=int, default=None,
                   help="Debug: sadece N dosya yukle")
    p.add_argument("--gnn-seeds", type=str, default="42",
                   help="GNN seedleri virgülle ('42' veya '42,123,2026'). "
                        "Birden fazla → mean±std rapor.")
    p.add_argument("--recurrent-dim", type=int, default=16,
                   help="EvolveGCN-H-Improved recurrent dim (ablation için).")
    p.add_argument("--dump-predictions", action="store_true",
                   help="Tabular modeller için y_pred dump (McNemar test için).")
    # ─── PHASE F flags (HYPOTHESES.md) ───────────────────────────────────────
    p.add_argument("--extract-workers", type=int, default=1,
                   help="Ozellik cikarimi + GNN dizisi kurulumu icin paralel surec (dosya basina)")
    p.add_argument("--threads", type=int, default=16,
                   help="Tablosal modeller + torch CPU is parcacigi siniri (paylasimli makine)")
    p.add_argument("--lp-variant", default="full",
                   choices=["full", "gru_only", "gat_only", "mean", "no_edge_attr", "no_edges"],
                   help="E5: Local-Preserving-GNN ablasyonu (yalniz --only-model local_preserving)")
    p.add_argument("--features", choices=["base", "plaus"], default="base",
                   help="E4: base = 20 ozellik; plaus = + 8 kinematik plausibility/akran dogrulama ozelligi")
    p.add_argument("--holdout", default=None,
                   help="E8: 'town=Town04' ya da 'weather=WetNoon' -> test yalniz o senaryolar (--scenario-meta gerekli)")
    p.add_argument("--scenario-meta", default=None, help="scenarios.csv (scenario_id, town, weather)")
    p.add_argument("--unit", choices=["window", "cpm"], default="window",
                   help="E3 tahmin birimi: window = (istasyon, 1 s) tum modeller; cpm = eski (tablosal CPM basina, "
                        "GNN senaryo sonu)")
    p.add_argument("--matching", choices=["deployable", "oracle"], default="deployable",
                   help="E2: tutarlilik + algi kenarlari. deployable = alici-tarafi eslestirme (groundTruthID yok); "
                        "oracle = groundTruthID (yalniz karsilastirma)")
    p.add_argument("--match-gate", type=float, default=4.0, help="E2 eslestirme kapisi (m); validation'da secilir")
    p.add_argument("--gnn-window", choices=["tick", "all"], default="tick",
                   help="E10.2: GNN anlik goruntusu yalniz ts tikinden (tick, eski) ya da pencerenin tum tiklerinden (all)")
    p.add_argument("--lp-conv", choices=["gatv2", "transformer"], default="gatv2",
                   help="E10.3: LP komsu katmani; transformer = edge_attr mesaja da girer")
    p.add_argument("--gnn-edge-mode", choices=["perception", "proximity", "proximity_only", "expected"],
                   default="perception",
                   help="PHASE F: graph edge construction. perception=CPM only (default), "
                        "proximity=CPM∪<100m, proximity_only=<100m only (no CPM).")
    p.add_argument("--gnn-proximity-m", type=float, default=100.0,
                   help="PHASE F: proximity threshold in meters (default 100).")
    p.add_argument("--gnn-loss-mode", choices=["per_snap", "final_snap", "auto"],
                   default="auto",
                   help="PHASE F H2: GNN training loss aggregation. "
                        "per_snap=avg over T snapshots (PIMRC/current), "
                        "final_snap=only last snapshot (matches eval). auto=per-model default.")
    p.add_argument("--gnn-loss-fn", choices=["ce", "mse"], default="ce",
                   help="PHASE F H4: cross-entropy (default) or MSE (PIMRC original).")
    p.add_argument("--gnn-class-weight", choices=["true", "false"], default="true",
                   help="PHASE F H4: enable class weighting (default true). false = PIMRC fidelity.")
    p.add_argument("--gnn-val-ckpt", choices=["true", "false"], default="false",
                   help="PHASE F H7: val-best checkpoint + early stopping (default false = legacy).")
    p.add_argument("--gnn-patience", type=int, default=10,
                   help="PHASE F H7: early-stop patience (epochs without val improvement).")
    p.add_argument("--gnn-lr", type=float, default=1e-3,
                   help="PHASE F H8: GNN learning rate (default 1e-3). Tune via phase_f_hp_sweep.sh.")
    p.add_argument("--subset-n", type=int, default=None,
                   help="PHASE F smoke: only use first N scenarios (after split). For dev only.")
    p.add_argument("--skip-tabular", action="store_true",
                   help="PHASE F: skip Mahalanobis/RF/LGBM/XGBoost/TabNet (GNN-only ablation).")
    p.add_argument("--jsonl-cache", choices=["true", "false"], default="true",
                   help="PHASE F: pickle-cache tabular feature DataFrame across variants. "
                        "Default true → first variant builds, rest hit cache.")
    p.add_argument("--cache-dir", type=str, default=None,
                   help="Override cache location (default: ~/.cache/cpmbench).")
    p.add_argument("--rebuild-cache", action="store_true",
                   help="Force rebuild of JSONL feature cache even if hit exists.")
    return p.parse_args()


# ─── Metrik hesaplama ──────────────────────────────────────────────────────────

# E3: son degerlendirilen modelin tahminleri (_save_partial birim dokumunu yazar)
_LAST: dict = {}
# Paylasimli makine: OpenMP tum cekirdekleri isteyince (LightGBM + torch iki runtime) takiliyor -> sinir
N_THREADS = {"n": 16}
_UNIT = {"mode": "cpm"}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    y_prob: np.ndarray = None) -> dict:
    _LAST.update(y_true=np.asarray(y_true), y_pred=np.asarray(y_pred),
                 y_prob=None if y_prob is None else np.asarray(y_prob), keys=None)
    m = {
        "F1":        round(f1_score(y_true, y_pred, zero_division=0), 4),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
    }
    try:
        m["MCC"] = round(matthews_corrcoef(y_true, y_pred), 4)
    except Exception:
        m["MCC"] = float("nan")
    if y_prob is not None:
        try:
            m["AUC"] = round(roc_auc_score(y_true, y_prob), 4)
        except Exception:
            m["AUC"] = float("nan")
    else:
        m["AUC"] = float("nan")
    return m


def per_attack_f1(y_true_bin: np.ndarray, y_pred_bin: np.ndarray,
                  label_strs: np.ndarray) -> dict:
    """Her saldiri tipi icin F1 hesaplar.
    E3 (unit=window): label_strs = birimin senaryo saldiri tipi; tanim GNN ile ayni (eval_unit)."""
    if _UNIT["mode"] == "window":
        return per_attack_unit_f1(y_true_bin, y_pred_bin, label_strs, ATTACK_TYPES)
    results = {}
    for att in ATTACK_TYPES:
        mask = (label_strs == att) | (label_strs == "benign")
        if mask.sum() == 0:
            continue
        yt = y_true_bin[mask]
        yp = y_pred_bin[mask]
        results[att] = round(f1_score(yt, yp, zero_division=0), 4)
    return results


# ─── Tabular modeller ──────────────────────────────────────────────────────────

def train_mahalanobis(X_train, y_train, X_test, y_test, label_strs_test,
                      percentile=95):
    """
    Unsupervised Mahalanobis distance: sadece benign ornekler uzerinde fit.
    Esik: train setindeki benign orneklerin %percentile Mahal. mesafesi.
    """
    X_benign = X_train[y_train == 0]
    cov = EmpiricalCovariance().fit(X_benign)

    d_train = cov.mahalanobis(X_train)
    threshold = np.percentile(cov.mahalanobis(X_benign), percentile)

    d_test = cov.mahalanobis(X_test)
    y_pred = (d_test > threshold).astype(int)
    # Raw Mahalanobis distance as score (AUC is rank-based, monotonic
    # normalisation unnecessary and test-set-dependent).
    y_prob = d_test

    metrics = compute_metrics(y_test, y_pred, y_prob)
    pa_f1 = per_attack_f1(y_test, y_pred, label_strs_test)
    return metrics, pa_f1


def train_rf(X_train, y_train, X_test, y_test, label_strs_test, seed):
    clf = RandomForestClassifier(n_estimators=300, n_jobs=N_THREADS["n"], random_state=seed)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, y_pred, y_prob)
    pa_f1 = per_attack_f1(y_test, y_pred, label_strs_test)
    return metrics, pa_f1


def train_lgb(X_train, y_train, X_val, y_val, X_test, y_test, label_strs_test, seed):
    dtrain = lgb.Dataset(X_train, label=y_train)
    dval = lgb.Dataset(X_val, label=y_val)
    params = {
        "objective": "binary", "metric": "binary_logloss",
        "num_leaves": 63, "learning_rate": 0.05,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 5,
        "seed": seed, "verbose": -1, "num_threads": N_THREADS["n"],
    }
    clf = lgb.train(params, dtrain, num_boost_round=500,
                    valid_sets=[dval],
                    callbacks=[lgb.early_stopping(30, verbose=False),
                               lgb.log_evaluation(-1)])
    y_prob = clf.predict(X_test)
    y_pred = (y_prob > 0.5).astype(int)
    metrics = compute_metrics(y_test, y_pred, y_prob)
    pa_f1 = per_attack_f1(y_test, y_pred, label_strs_test)
    return metrics, pa_f1


def train_xgb(X_train, y_train, X_val, y_val, X_test, y_test, label_strs_test, seed):
    clf = xgb.XGBClassifier(
        n_estimators=500, learning_rate=0.05, max_depth=6,
        use_label_encoder=False, eval_metric="logloss",
        early_stopping_rounds=30, random_state=seed, n_jobs=N_THREADS["n"],
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    y_prob = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_prob > 0.5).astype(int)
    metrics = compute_metrics(y_test, y_pred, y_prob)
    pa_f1 = per_attack_f1(y_test, y_pred, label_strs_test)
    return metrics, pa_f1


def train_tabnet_model(X_train, y_train, X_val, y_val, X_test, y_test,
                       label_strs_test, seed, epochs):
    clf = TabNetClassifier(
        n_d=32, n_a=32, n_steps=4, gamma=1.3,
        n_independent=2, n_shared=2,
        optimizer_fn=torch.optim.Adam, optimizer_params={"lr": 2e-3},
        scheduler_params={"gamma": 0.95, "step_size": 10},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        mask_type="sparsemax",
        seed=seed,
        device_name="cuda" if torch.cuda.is_available() else "cpu",
        verbose=0,
    )
    clf.fit(
        X_train=X_train, y_train=y_train,
        eval_set=[(X_val, y_val)],
        eval_name=["val"],
        eval_metric=["auc"],
        max_epochs=epochs,
        patience=20,
        batch_size=4096,
        virtual_batch_size=256,
        drop_last=False,
    )
    y_prob = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_prob > 0.5).astype(int)
    metrics = compute_metrics(y_test, y_pred, y_prob)
    pa_f1 = per_attack_f1(y_test, y_pred, label_strs_test)
    return metrics, pa_f1


# ─── GNN modelleri ─────────────────────────────────────────────────────────────

def _gnn_cache_path(cache_dir: Path, scenario_file: Path,
                    edge_mode: str, proximity_m: float) -> Path:
    """Per-scenario, per-config cache file. Anahtar: yayimlanan .jsonl VE .ann.jsonl mtime'i (denetim 8.5: etiket yeniden
    yazilip yayimlanan dosya degismezse eski etiketli dizi kullaniliyordu), GNN girdi ayari (gnn_cfg_tag: pencere, stride,
    surum)."""
    mtime = _scenario_mtime(scenario_file)
    key_str = (f"{matching_tag()}|{gnn_cfg_tag()}|{scenario_file.resolve()}|{edge_mode}|{proximity_m}|{mtime:.3f}")
    h = hashlib.sha1(key_str.encode()).hexdigest()[:12]
    # v3: consistency in world frame (FEATURE_VERSION); v2: snapshots now carry edge_attr (PHASE G-LP) — bump invalidates pre-edge_attr caches
    subdir = cache_dir / "gnn_seqs_v5" / f"{edge_mode}_p{proximity_m:.0f}"
    return subdir / f"{scenario_file.stem}_{h}.pkl"


_EXTRACT_WORKERS = {"n": 1}


def _scenario_mtime(scenario_file: Path) -> float:
    """Yayimlanan dosya ile annotation'in en yeni mtime'i (sembolik bagda hedefin)."""
    from annotations import ann_path
    ts = [scenario_file.stat().st_mtime]
    ap = ann_path(scenario_file)
    if ap.exists():
        ts.append(ap.stat().st_mtime)
    return max(ts)


def _cache_fresh(cp: Path, scenario_file: Path) -> bool:
    """Tazelik kontrolu (8.5): onbellek dosyasi kaynaklardan (jsonl + ann) yeni olmali."""
    return cp.exists() and cp.stat().st_mtime >= _scenario_mtime(scenario_file)


def _build_seq_job(a):
    """Isci diziyi dogrudan onbellege yazar (tensorleri surecler arasi tasimak fd tuketiyordu: EMFILE)."""
    f, feature_cols, edge_mode, prox, cp = a
    seq = build_scenario_graph_sequence(f, feature_cols, edge_mode=edge_mode, proximity_threshold_m=prox)
    cp.parent.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix(f".pkl.tmp{os.getpid()}")
    with open(tmp, "wb") as fp:
        pickle.dump(seq, fp, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(cp)
    return str(cp)


def load_gnn_sequences(dataset_dir: Path, scenario_ids: list, feature_cols: list,
                       edge_mode: str = "perception",
                       proximity_threshold_m: float = 100.0,
                       cache_dir: Optional[Path] = None,
                       rebuild_cache: bool = False):
    from annotations import scenario_path
    sequences = []
    cache_hits = 0
    cache_writes = 0
    t0 = time.time()
    if _EXTRACT_WORKERS["n"] > 1 and cache_dir is not None:
        # Eksik onbellekleri paralel kur; asagidaki dongu sonra hepsini onbellekten okur
        todo = []
        for sid in scenario_ids:
            f = scenario_path(dataset_dir, sid)
            if f.exists():
                cp = _gnn_cache_path(cache_dir, f, edge_mode, proximity_threshold_m)
                if rebuild_cache or not _cache_fresh(cp, f):
                    todo.append((f, cp))
        if todo:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(_EXTRACT_WORKERS["n"]) as pool:
                for _ in pool.imap_unordered(_build_seq_job,
                        [(f, feature_cols, edge_mode, proximity_threshold_m, cp) for f, cp in todo], chunksize=1):
                    pass
            rebuild_cache = False
    for sid in scenario_ids:
        f = scenario_path(dataset_dir, sid)
        if not f.exists():
            continue
        cpath: Optional[Path] = None
        if cache_dir is not None:
            cpath = _gnn_cache_path(cache_dir, f, edge_mode, proximity_threshold_m)
            if _cache_fresh(cpath, f) and not rebuild_cache:
                with open(cpath, "rb") as fp:
                    seq = pickle.load(fp)
                if seq is not None:
                    sequences.append(seq)
                    cache_hits += 1
                continue
        seq = build_scenario_graph_sequence(
            f, feature_cols,
            edge_mode=edge_mode,
            proximity_threshold_m=proximity_threshold_m,
        )
        if seq is not None:
            sequences.append(seq)
        if cpath is not None:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            tmp = cpath.with_suffix(".pkl.tmp")
            with open(tmp, "wb") as fp:
                pickle.dump(seq, fp, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(cpath)
            cache_writes += 1
    if cache_dir is not None and (cache_hits or cache_writes):
        print(f"  [gnn cache] {cache_hits} hit / {cache_writes} write "
              f"({edge_mode}, p{proximity_threshold_m:.0f}) in {time.time()-t0:.1f}s",
              flush=True)
    return sequences


def normalize_gnn_sequences(sequences: list, stats: dict = None) -> dict:
    """
    Node feature'larina z-score normalizasyon uygula (in-place).
    Train icin stats=None ver → fit + transform. Test icin train stats'i ver → sadece transform.
    Raw feature'lar farkli skalalarda (speed 0-30, pos_variance 0-1000) → GCN saturate ediyor.
    """
    if stats is None:
        all_x = torch.cat([snap.x for seq in sequences for snap in seq["snapshots"]], dim=0)
        mean = all_x.mean(dim=0)
        std = all_x.std(dim=0)
        const_mask = std == 0
        if const_mask.any():
            print(f"  Constant features (std=0) → kept as zero after centering: "
                  f"{const_mask.nonzero(as_tuple=True)[0].tolist()}", flush=True)
            std = std.clone()
            std[const_mask] = 1.0
        stats = {"mean": mean, "std": std}

        # Edge-attr stats (PHASE G-LP). Snapshots always carry edge_attr now, but
        # only edge-attention models (local_preserving) consume it; z-scoring it is
        # harmless for the others. Fit on train edges, mirror the node-feature path.
        edge_rows = [snap.edge_attr for seq in sequences for snap in seq["snapshots"]
                     if getattr(snap, "edge_attr", None) is not None
                     and snap.edge_attr.numel() > 0]
        if edge_rows:
            all_e = torch.cat(edge_rows, dim=0)
            e_std = all_e.std(dim=0).clone()
            e_std[e_std == 0] = 1.0
            stats["edge_mean"] = all_e.mean(dim=0)
            stats["edge_std"] = e_std

    mean, std = stats["mean"], stats["std"]
    e_mean, e_std = stats.get("edge_mean"), stats.get("edge_std")
    for seq in sequences:
        for snap in seq["snapshots"]:
            snap.x = (snap.x - mean) / std
            ea = getattr(snap, "edge_attr", None)
            if e_mean is not None and ea is not None and ea.numel() > 0:
                snap.edge_attr = (ea - e_mean) / e_std
    return stats


def train_eval_gnn(model_cls, model_kwargs, train_seqs, test_seqs,
                   label_strs_test_map, epochs, seed,
                   val_seqs=None, train_kwargs: dict = None):
    """Single-seed GNN train + eval. Returns (metrics, per_attack_f1, model).

    train_kwargs forwarded to train_gnn (lr, val_sequences, patience, loss_mode,
    loss_fn, class_weight). val_seqs deprecated — pass via train_kwargs.
    """
    torch.manual_seed(seed)
    in_ch = train_seqs[0]["snapshots"][0].x.shape[1]
    model = model_cls(in_channels=in_ch, **model_kwargs)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  {model_cls.__name__} {model_kwargs}: {n_params:,} parametre", flush=True)
    tkw = dict(train_kwargs or {})
    if val_seqs is not None and "val_sequences" not in tkw:
        tkw["val_sequences"] = val_seqs
    tkw.setdefault("unit", "window" if _UNIT["mode"] == "window" else "scenario")
    model = train_gnn(model, train_seqs, epochs=epochs, **tkw)
    unit_rows = [] if tkw["unit"] == "window" else None
    y_true, y_pred, y_score, per_attack = eval_gnn(model, test_seqs, unit=tkw["unit"], unit_rows=unit_rows)
    metrics = compute_metrics(y_true, y_pred, y_score)
    if unit_rows is not None:
        _LAST["keys"] = pd.DataFrame([r[:3] for r in unit_rows], columns=KEY)
        pa_f1 = per_attack_unit_f1(y_true, y_pred, [r[6] for r in unit_rows], ATTACK_TYPES)
    else:
        pa_f1 = {att: round(f1_score(yt, yp, zero_division=0), 4)
                 for att, (yt, yp) in per_attack.items() if len(yt) > 0}
    return metrics, pa_f1, model


def train_eval_gnn_multiseed(model_cls, model_kwargs, train_seqs, test_seqs,
                             label_strs_test_map, epochs, seeds,
                             val_seqs=None, train_kwargs: dict = None):
    """Multi-seed GNN: returns mean+std metrics and mean per-attack F1.

    metrics: {"F1": mean, "F1_std": std, "Precision": ..., ...}
    """
    all_metrics = []
    all_pa = []
    for s in seeds:
        m, pa, _ = train_eval_gnn(model_cls, model_kwargs, train_seqs, test_seqs,
                                  label_strs_test_map, epochs, s,
                                  val_seqs=val_seqs, train_kwargs=train_kwargs)
        print(f"    seed={s} -> {m}", flush=True)
        all_metrics.append(m)
        all_pa.append(pa)

    keys = ["F1", "Precision", "Recall", "MCC", "AUC"]
    out_metrics = {}
    for k in keys:
        vals = [m[k] for m in all_metrics]
        out_metrics[k] = round(float(np.mean(vals)), 4)
        out_metrics[k + "_std"] = round(float(np.std(vals)), 4)

    all_atts = set().union(*[set(pa.keys()) for pa in all_pa])
    out_pa = {a: round(float(np.mean([pa.get(a, 0.0) for pa in all_pa])), 4)
              for a in all_atts}
    return out_metrics, out_pa


# ─── Formatlama ────────────────────────────────────────────────────────────────

def format_latex_table(results: dict) -> str:
    models_order = [
        "Mahalanobis", "Random Forest", "LightGBM", "XGBoost",
        "TabNet", "EvolveGCNO", "TGN",
    ]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Misbehavior detection results on CPMBench (494 scenarios, 3.58M CPM records).}",
        r"\label{tab:results}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Method & Precision & Recall & F1 & AUC \\",
        r"\midrule",
    ]
    for m in models_order:
        if m not in results:
            continue
        r = results[m]
        auc = f"{r['AUC']:.4f}" if not np.isnan(r["AUC"]) else "--"
        lines.append(
            f"{m} & {r['Precision']:.4f} & {r['Recall']:.4f} & {r['F1']:.4f} & {auc} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    set_matching(args.matching, args.match_gate)
    N_THREADS["n"] = args.threads
    _EXTRACT_WORKERS["n"] = args.extract_workers
    set_feature_set(args.features)
    set_gnn_window(args.gnn_window)
    print(f"features: {args.features} ({len(FEATURE_COLS)}), gnn window: {args.gnn_window}")
    torch.set_num_threads(args.threads)
    print(f"matching: {args.matching} (gate {args.match_gate} m)")
    dataset_dir = Path(args.dataset)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== CPMBench Benchmark ===")
    print(f"Dataset : {dataset_dir}")
    print(f"Output  : {output_dir}")
    print(f"Device  : {DEVICE}")

    # ── 1. Feature extraction ──────────────────────────────────────────────────
    t0 = time.time()
    cache_dir = None
    if args.jsonl_cache == "true":
        cache_dir = Path(args.cache_dir) if args.cache_dir else Path.home() / ".cache" / "cpmbench"
    gnn_cache_dir = cache_dir  # GNN sequence cache shares the same root
    df = load_dataset(dataset_dir, max_files=args.max_files,
                      cache_dir=cache_dir, rebuild_cache=args.rebuild_cache,
                      workers=args.extract_workers)
    print(f"Feature extraction: {time.time()-t0:.1f}s  |  {len(df):,} rows  |  "
          f"{df['scenario_id'].nunique()} scenarios")
    print("Label distribution:\n", df["label_str"].value_counts().to_string())

    if args.holdout:
        col, val = args.holdout.split("=", 1)
        meta = pd.read_csv(args.scenario_meta)
        df_train, df_val, df_test = holdout_split(df, meta, col, val, seed=args.seed)
        print(f"[holdout {col}={val}] test senaryo: {df_test['scenario_id'].nunique()}")
    else:
        df_train, df_val, df_test = scenario_split(df, seed=args.seed)

    # PHASE F: subset-n for smoke tests — take first N scenarios per split (deterministic).
    if args.subset_n is not None and args.subset_n > 0:
        def _subset(df, n):
            keep = df["scenario_id"].drop_duplicates().head(n)
            return df[df["scenario_id"].isin(keep)].copy()
        n_train = args.subset_n
        n_val = max(1, args.subset_n // 5)
        n_test = max(1, args.subset_n // 5)
        df_train = _subset(df_train, n_train)
        df_val = _subset(df_val, n_val)
        df_test = _subset(df_test, n_test)
        print(f"[subset-n={args.subset_n}] train={n_train}, val={n_val}, test={n_test} scenarios")

    print(f"\nSplit — train: {len(df_train):,}  val: {len(df_val):,}  test: {len(df_test):,}")

    _UNIT["mode"] = args.unit
    tab_keys_test = None
    if args.unit == "window":
        # E3: tablosallar da (istasyon, 1 s) biriminde; ayni ufukta gecikmeli/kumulatif baglam
        t0 = time.time()
        u_train, tab_cols = make_units(df_train, FEATURE_COLS)
        u_val, _ = make_units(df_val, FEATURE_COLS)
        u_test, _ = make_units(df_test, FEATURE_COLS)
        print(f"Units (scenario, station, 1 s): train {len(u_train):,}  val {len(u_val):,}  "
              f"test {len(u_test):,}  | {len(tab_cols)} features  ({time.time()-t0:.0f}s)")
        tr_src, va_src, te_src = u_train, u_val, u_test
        label_strs_test = u_test["scenario_attack"].values
        tab_keys_test = u_test[KEY].reset_index(drop=True)
    else:
        if "core" in df_train:
            raise SystemExit("--unit cpm cekirdek arac ayrimi yapmaz; sensor verisinde --unit window kullan")
        tab_cols = FEATURE_COLS
        tr_src, va_src, te_src = df_train, df_val, df_test
        label_strs_test = df_test["label_str"].values

    scaler = StandardScaler()
    X_train = scaler.fit_transform(tr_src[tab_cols].values)
    X_val   = scaler.transform(va_src[tab_cols].values)
    X_test  = scaler.transform(te_src[tab_cols].values)

    y_train = tr_src["label_bin"].values
    y_val   = va_src["label_bin"].values
    y_test  = te_src["label_bin"].values

    all_results = {}
    all_pa_f1   = {}

    def _save_partial(tag: str = "partial"):
        # E3: son modelin birim tahminleri (E6 bootstrap/McNemar-yerine eslestirilmis analiz icin)
        if args.unit == "window" and all_results and _LAST.get("y_pred") is not None:
            name = list(all_results)[-1]
            keys = _LAST.get("keys")
            if keys is None:
                keys = tab_keys_test
            if keys is not None and len(keys) == len(_LAST["y_pred"]):
                d = keys.copy()
                d["y_true"], d["y_pred"] = _LAST["y_true"], _LAST["y_pred"]
                d["p_attack"] = _LAST["y_prob"] if _LAST["y_prob"] is not None else np.nan
                d.to_csv(output_dir / f"pred_units_{name.replace(' ', '_')}.csv.gz", index=False)
            _LAST["y_pred"] = None
        rows = []
        for mn, mm in all_results.items():
            r = {"Model": mn, **mm}
            for att in ATTACK_TYPES:
                r[f"F1_{att}"] = all_pa_f1.get(mn, {}).get(att, float("nan"))
            rows.append(r)
        pd.DataFrame(rows).to_csv(output_dir / f"table3_{tag}.csv", index=False)

    gnn_seeds = [int(s) for s in args.gnn_seeds.split(",") if s.strip()]
    print(f"GNN seeds: {gnn_seeds}  ({'multi-seed mean±std' if len(gnn_seeds)>1 else 'single seed'})")

    # PHASE F: assemble GNN training kwargs once (used by all GNN paths below).
    gnn_train_kwargs = {
        "lr": args.gnn_lr,
        "patience": args.gnn_patience if args.gnn_val_ckpt == "true" else 0,
        "loss_mode": args.gnn_loss_mode,
        "loss_fn": args.gnn_loss_fn,
        "class_weight": args.gnn_class_weight == "true",
    }
    gnn_use_val = args.gnn_val_ckpt == "true"
    print(f"GNN flags: edge_mode={args.gnn_edge_mode}, loss_mode={args.gnn_loss_mode}, "
          f"loss_fn={args.gnn_loss_fn}, class_weight={args.gnn_class_weight}, "
          f"val_ckpt={args.gnn_val_ckpt}, patience={gnn_train_kwargs['patience']}, "
          f"lr={args.gnn_lr}")

    # ── only-model: tek EvolveGCN-H varyantını izole koş ──────────────────────
    if args.only_model in ("evolvegcn_hi", "evolvegcn_wideresid", "local_preserving"):
        if args.only_model == "evolvegcn_wideresid":
            _only_cls, _only_name, _only_tag = (
                EvolveGCNHWideResidModel, "EvolveGCN-H-WideResid", "evolvegcn_wideresid")
        elif args.only_model == "local_preserving":
            _only_cls, _only_name, _only_tag = (
                LocalTemporalPreservingGNNModel, "Local-Preserving-GNN", "local_preserving")
        else:
            _only_cls, _only_name, _only_tag = (
                EvolveGCNHImprovedModel, "EvolveGCN-H-Improved", "evolvegcn_hi")
        train_scenarios = df_train["scenario_id"].unique().tolist()
        val_scenarios   = df_val["scenario_id"].unique().tolist()
        test_scenarios  = df_test["scenario_id"].unique().tolist()
        print(f"\n[only-model] {_only_name} (loading "
              f"{len(train_scenarios)} train / {len(val_scenarios)} val / "
              f"{len(test_scenarios)} test graphs)...")
        t0 = time.time()
        gnn_loader_kw = {"edge_mode": args.gnn_edge_mode,
                         "proximity_threshold_m": args.gnn_proximity_m,
                         "cache_dir": gnn_cache_dir,
                         "rebuild_cache": args.rebuild_cache}
        train_seqs = load_gnn_sequences(dataset_dir, train_scenarios, FEATURE_COLS, **gnn_loader_kw)
        val_seqs   = load_gnn_sequences(dataset_dir, val_scenarios,   FEATURE_COLS, **gnn_loader_kw) if gnn_use_val else None
        test_seqs  = load_gnn_sequences(dataset_dir, test_scenarios,  FEATURE_COLS, **gnn_loader_kw)
        print(f"  Loaded {len(train_seqs)} train / "
              f"{len(val_seqs) if val_seqs else 0} val / {len(test_seqs)} test sequences",
              flush=True)
        gnn_stats = normalize_gnn_sequences(train_seqs)
        if val_seqs is not None:
            normalize_gnn_sequences(val_seqs, stats=gnn_stats)
        normalize_gnn_sequences(test_seqs, stats=gnn_stats)

        node_counts = [seq["num_nodes"] for seq in train_seqs]
        median_nodes = int(np.median(node_counts))
        print(f"  Node count: median={median_nodes}, "
              f"min={min(node_counts)}, max={max(node_counts)}", flush=True)

        ehi_kwargs = {"num_of_nodes": median_nodes,
                      "recurrent_dim": args.recurrent_dim}
        if args.only_model == "local_preserving":
            ehi_kwargs["variant"] = args.lp_variant
            ehi_kwargs["conv"] = args.lp_conv
            if args.lp_variant != "full":
                _only_name, _only_tag = f"{_only_name}[{args.lp_variant}]", f"{_only_tag}_{args.lp_variant}"
            # edge_dim from the actual per-snapshot edge_attr (4-dim by construction)
            ehi_kwargs["edge_dim"] = next(
                (s.edge_attr.shape[1] for seq in train_seqs for s in seq["snapshots"]
                 if getattr(s, "edge_attr", None) is not None and s.edge_attr.numel() > 0),
                EDGE_FEATURE_DIM)
        if len(gnn_seeds) > 1:
            m, pa = train_eval_gnn_multiseed(
                _only_cls, ehi_kwargs,
                train_seqs, test_seqs, {}, args.gnn_epochs, gnn_seeds,
                val_seqs=val_seqs, train_kwargs=gnn_train_kwargs,
            )
        else:
            m, pa, _ = train_eval_gnn(
                _only_cls, ehi_kwargs,
                train_seqs, test_seqs, {}, args.gnn_epochs, gnn_seeds[0],
                val_seqs=val_seqs, train_kwargs=gnn_train_kwargs,
            )
        all_results[_only_name] = m
        all_pa_f1[_only_name] = pa
        print(f"  {m}  ({time.time()-t0:.0f}s)", flush=True)
        _save_partial(_only_tag)

        rows = [{"Model": _only_name, **m,
                 **{f"F1_{a}": pa.get(a, float("nan")) for a in ATTACK_TYPES}}]
        pd.DataFrame(rows).to_csv(output_dir / f"table3_{_only_tag}.csv", index=False)
        print(f"\nSaved: {output_dir / f'table3_{_only_tag}.csv'}", flush=True)
        return

    # ── 2. Tabular modeller (PHASE F: skip with --skip-tabular) ────────────────
    if args.skip_tabular:
        print("\n[1-5/7] Tabular models skipped (--skip-tabular)", flush=True)
    else:
        print("\n[1/7] Mahalanobis...", flush=True)
        m, pa = train_mahalanobis(X_train, y_train, X_test, y_test, label_strs_test)
        all_results["Mahalanobis"] = m; all_pa_f1["Mahalanobis"] = pa
        print(f"  {m}", flush=True); _save_partial()

        print("\n[2/7] Random Forest...", flush=True)
        t0 = time.time()
        m, pa = train_rf(X_train, y_train, X_test, y_test, label_strs_test, args.seed)
        all_results["Random Forest"] = m; all_pa_f1["Random Forest"] = pa
        print(f"  {m}  ({time.time()-t0:.0f}s)", flush=True); _save_partial()

        print("\n[3/7] LightGBM...", flush=True)
        t0 = time.time()
        m, pa = train_lgb(X_train, y_train, X_val, y_val, X_test, y_test, label_strs_test, args.seed)
        all_results["LightGBM"] = m; all_pa_f1["LightGBM"] = pa
        print(f"  {m}  ({time.time()-t0:.0f}s)", flush=True); _save_partial()

        print("\n[4/7] XGBoost...", flush=True)
        t0 = time.time()
        m, pa = train_xgb(X_train, y_train, X_val, y_val, X_test, y_test, label_strs_test, args.seed)
        all_results["XGBoost"] = m; all_pa_f1["XGBoost"] = pa
        print(f"  {m}  ({time.time()-t0:.0f}s)", flush=True); _save_partial()

        print("\n[5/7] TabNet...", flush=True)
        t0 = time.time()
        m, pa = train_tabnet_model(
            X_train, y_train, X_val, y_val, X_test, y_test,
            label_strs_test, args.seed, args.tabnet_epochs
        )
        all_results["TabNet"] = m; all_pa_f1["TabNet"] = pa
        print(f"  {m}  ({time.time()-t0:.0f}s)", flush=True); _save_partial()

    # ── 3. GNN modeller ────────────────────────────────────────────────────────
    if not args.skip_gnn:
        train_scenarios = df_train["scenario_id"].unique().tolist()
        val_scenarios   = df_val["scenario_id"].unique().tolist()
        test_scenarios  = df_test["scenario_id"].unique().tolist()
        gnn_loader_kw = {"edge_mode": args.gnn_edge_mode,
                         "proximity_threshold_m": args.gnn_proximity_m,
                         "cache_dir": gnn_cache_dir,
                         "rebuild_cache": args.rebuild_cache}

        print(f"\n[6/7] EvolveGCNO (loading {len(train_scenarios)} train / "
              f"{len(val_scenarios) if gnn_use_val else 0} val / "
              f"{len(test_scenarios)} test graphs, edge_mode={args.gnn_edge_mode})...")
        t0 = time.time()
        train_seqs = load_gnn_sequences(dataset_dir, train_scenarios, FEATURE_COLS, **gnn_loader_kw)
        val_seqs   = load_gnn_sequences(dataset_dir, val_scenarios,   FEATURE_COLS, **gnn_loader_kw) if gnn_use_val else None
        test_seqs  = load_gnn_sequences(dataset_dir, test_scenarios,  FEATURE_COLS, **gnn_loader_kw)
        print(f"  Loaded {len(train_seqs)} train / "
              f"{len(val_seqs) if val_seqs else 0} val / {len(test_seqs)} test sequences", flush=True)
        gnn_stats = normalize_gnn_sequences(train_seqs)
        if val_seqs is not None:
            normalize_gnn_sequences(val_seqs, stats=gnn_stats)
        normalize_gnn_sequences(test_seqs, stats=gnn_stats)
        print(f"  Feature normalization applied (z-score, fit on train)", flush=True)

        gnn_runner = (train_eval_gnn_multiseed if len(gnn_seeds) > 1
                      else lambda *a, **k: train_eval_gnn(*a, **k)[:2])
        gnn_seed_arg = gnn_seeds if len(gnn_seeds) > 1 else gnn_seeds[0]

        m, pa = gnn_runner(
            EvolveGCNModel, {"hidden": 64},
            train_seqs, test_seqs, {}, args.gnn_epochs, gnn_seed_arg,
            val_seqs=val_seqs, train_kwargs=gnn_train_kwargs,
        )
        all_results["EvolveGCNO"] = m; all_pa_f1["EvolveGCNO"] = pa
        print(f"  {m}  ({time.time()-t0:.0f}s)", flush=True); _save_partial()

        print("\n[7/7] TGN...", flush=True)
        t0 = time.time()
        m, pa = gnn_runner(
            TGNModel, {"memory_dim": 64, "hidden": 64},
            train_seqs, test_seqs, {}, args.gnn_epochs, gnn_seed_arg,
            val_seqs=val_seqs, train_kwargs=gnn_train_kwargs,
        )
        all_results["TGN"] = m; all_pa_f1["TGN"] = pa
        print(f"  {m}  ({time.time()-t0:.0f}s)", flush=True); _save_partial()
    else:
        print("\n[6-7/7] GNN atlanıyor (--skip-gnn)")

    # ── 4. Sonuçları kaydet ────────────────────────────────────────────────────
    rows = []
    for model_name, metrics in all_results.items():
        row = {"Model": model_name, **metrics}
        pa = all_pa_f1.get(model_name, {})
        for att in ATTACK_TYPES:
            row[f"F1_{att}"] = pa.get(att, float("nan"))
            if f"{att}_recall" in pa:
                row[f"Recall_{att}"] = pa[f"{att}_recall"]
        if "benign_only_FPR" in pa:
            row["FPR_benign_only"] = pa["benign_only_FPR"]
        rows.append(row)

    results_df = pd.DataFrame(rows)
    results_df.to_csv(output_dir / "table3.csv", index=False)
    print(f"\n✓ Saved: {output_dir / 'table3.csv'}")

    # Per-attack F1
    pa_rows = []
    for model_name, pa in all_pa_f1.items():
        for att, f1_val in pa.items():
            pa_rows.append({"Model": model_name, "Attack": att, "F1": f1_val})
    if pa_rows:
        pd.DataFrame(pa_rows).to_csv(output_dir / "per_attack_f1.csv", index=False)
        print(f"✓ Saved: {output_dir / 'per_attack_f1.csv'}")

    # LaTeX tablosu
    latex = format_latex_table(all_results)
    (output_dir / "table3_latex.txt").write_text(latex)
    print(f"✓ Saved: {output_dir / 'table3_latex.txt'}")

    # Metadata
    meta = {
        "dataset": str(dataset_dir),
        "num_scenarios": int(df["scenario_id"].nunique()),
        "num_cpms": int(len(df)),
        "train_scenarios": int(df_train["scenario_id"].nunique()),
        "test_scenarios": int(df_test["scenario_id"].nunique()),
        "seed": args.seed,
    }
    (output_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))

    # Terminal ozeti
    print("\n=== Table 3 ===")
    print(results_df[["Model", "F1", "Precision", "Recall", "AUC"]].to_string(index=False))
    print("\n" + latex)


if __name__ == "__main__":
    main()
