"""
R1 graf denetimi (a, b, d): uzlasi yapilandirmalariyla (e9_tune.consensus_trial; yeni ayar yok) kontrol kosulari.

  --graph G          LP grafi (e9_tune.GRAPHS) — uzlasi yapilandirmasinin grafinin yerine
  --variant V        LP varyanti (no_edges: kenarsiz)
  --shuffle          (b) her anlik goruntude kenarlar, giris/cikis derecesi korunarak rastgele yeniden baglanir (hedef sutunu
                     karistirilir, oz-dongu/tekrar reddedilir); edge_attr yeni ciftler icin HAM ozelliklerden yeniden hesaplanir
  --drop-cons        (d) capraz-arac tutarlilik ozellikleri cikarilir: mean/min_agreement, pos_variance, self_corrob,
                     self_resid, n_exp_peers (LP: ham x'te sifir, edge_attr'da |d mean_agree| sifir; GBM: sutunlar ve komsu
                     ozetlerindeki karsiliklari cikarilir)
Esik val'de; test F1 + birim tahminleri yazilir. Cikti: <out>/<ad>/s<tohum>.{json,test.csv.gz}

  python graf_kontrol.py --dataset WORK/e1_v3/v3_t3fix --family lp --graph perception_p100 --shuffle --seed 42 \
      --out WORK/results_r1/graf_kontrol --name main_lp_perc_shuf
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

import e9_tune as T

CONS_BASE = [17, 18, 19]          # mean_agreement, min_agreement, pos_variance (FEATURE_COLS indeksleri)
CONS_PLAUS = [25, 26, 27]         # self_corrob, self_resid, n_exp_peers
CONS_IDX = CONS_BASE + CONS_PLAUS
EDGE_CONS = 3                     # edge_attr: |d mean_agree|


def _edge_attr(x, ei):
    xs, xd = x[ei[0]], x[ei[1]]
    return torch.stack([(xs[:, 0] - xd[:, 0]).abs(),
                        torch.sqrt((xs[:, 1] - xd[:, 1]) ** 2 + (xs[:, 2] - xd[:, 2]) ** 2),
                        (xs[:, 3] - xd[:, 3]).abs(),
                        (xs[:, 17] - xd[:, 17]).abs()], dim=1)


def shuffle_edges(ei, rng, tries=200):
    """Derece koruyan yeniden baglama: kaynaklar sabit, hedefler permute; oz-dongu ve tekrar yok."""
    E = ei.size(1)
    if E < 2:
        return ei
    src, dst = ei[0].numpy(), ei[1].numpy()
    best, best_bad = None, None
    for _ in range(tries):
        d = rng.permutation(dst)
        pairs = set()
        bad = 0
        for s, t in zip(src, d):
            if s == t or (s, t) in pairs:
                bad += 1
            pairs.add((s, t))
        if bad == 0:
            return torch.tensor(np.stack([src, d]), dtype=torch.long)
        if best_bad is None or bad < best_bad:
            best, best_bad = d, bad
    keep, seen = [], set()
    for s, t in zip(src, best):
        if s != t and (s, t) not in seen:
            keep.append((s, t))
            seen.add((s, t))
    return torch.tensor(np.array(keep).T.reshape(2, -1), dtype=torch.long)


def transform_seqs(seqs, shuffle, drop_cons, rng, stat):
    for q in seqs:
        for sn in q["snapshots"]:
            if drop_cons:
                sn.x[:, CONS_IDX] = 0.0
            if shuffle:
                old = sn.edge_index
                sn.edge_index = shuffle_edges(old, rng)
                if old.size(1):
                    a = set(map(tuple, old.t().tolist()))
                    b = set(map(tuple, sn.edge_index.t().tolist()))
                    stat["E"] += len(a)
                    stat["same"] += len(a & b)
            ea = getattr(sn, "edge_attr", None)
            if ea is not None and ea.dim() == 2 and ea.size(1) == 8:      # E10 "expected": 4 beklenen-gorus + eski 4 sutun
                if drop_cons and ea.numel():
                    ea[:, 4 + EDGE_CONS] = 0.0                            # yalniz eski |d mean_agree|; beklenen-gorus sutunlari kalir
                continue
            if sn.edge_index.size(1):
                sn.edge_attr = _edge_attr(sn.x, sn.edge_index)
                if drop_cons:
                    sn.edge_attr[:, EDGE_CONS] = 0.0
            else:
                sn.edge_attr = torch.zeros((0, 4), dtype=torch.float)


def run_lp(cfg, a, split, cache_dir):
    import train_eval as te
    from feature_extractor import FEATURE_COLS
    from gnn_models import LocalTemporalPreservingGNNModel, train_gnn
    mode, prox = T.GRAPHS[cfg["graph"]]
    seqs = [te.load_gnn_sequences(Path(a.dataset), d["scenario_id"].unique().tolist(), FEATURE_COLS, edge_mode=mode,
                                  proximity_threshold_m=prox, cache_dir=cache_dir) for d in split]
    stat = {"E": 0, "same": 0}
    rng = np.random.default_rng(a.seed + 7919)
    for s in seqs:
        transform_seqs(s, a.shuffle, a.drop_cons, rng, stat)
    st = te.normalize_gnn_sequences(seqs[0])
    for s in seqs[1:]:
        te.normalize_gnn_sequences(s, stats=st)
    tr, va, tst = seqs
    torch.manual_seed(a.seed)
    edge_dim = next((sn.edge_attr.shape[1] for q in tr for sn in q["snapshots"]
                     if getattr(sn, "edge_attr", None) is not None and sn.edge_attr.numel() > 0), 4)
    model = LocalTemporalPreservingGNNModel(in_channels=tr[0]["snapshots"][0].x.shape[1], recurrent_dim=cfg["hidden"],
                                            edge_dim=edge_dim, dropout=cfg["dropout"], heads=cfg["heads"],
                                            gat_layers=cfg["gat_layers"], variant=cfg.get("variant", "full"),
                                            conv=cfg.get("conv", "gatv2"))
    model = train_gnn(model, tr, epochs=cfg["max_epochs"], lr=cfg["lr"], val_sequences=va, patience=cfg["patience"],
                      unit="window", weight_decay=cfg["weight_decay"], batch_size=cfg["batch_size"],
                      sched=cfg["sched"], shuffle_seed=a.seed)
    info = {"kenar_karistirma_ayni_kalan": stat["same"] / stat["E"] if a.shuffle and stat["E"] else None}
    return T._lp_rows(model, va), T._lp_rows(model, tst), info


def run_tab(family, cfg, a, split, cache_dir):
    from eval_unit import KEY, make_units
    from feature_extractor import FEATURE_COLS
    from sklearn.preprocessing import StandardScaler
    cols = [c for i, c in enumerate(FEATURE_COLS) if not (a.drop_cons and i in CONS_IDX)]
    us = [make_units(d, cols) for d in split]
    ucols = us[0][1]
    if family in T.BASE:
        from nbr_features import nbr_table
        nbr = nbr_table(Path(a.dataset), cache_dir)
        drop = set()
        if a.drop_cons:
            for c in nbr.columns:
                for k in CONS_IDX:
                    drop |= {c for suf in (f"_mean{k}", f"_max{k}") if c.endswith(suf)}
                drop |= {c for suf in (f"_emean{EDGE_CONS}", f"_emax{EDGE_CONS}") if c.endswith(suf)}
        ncols = [c for c in nbr.columns if c.startswith("nb_") and c not in drop]
        us = [(u.merge(nbr[KEY + ncols], on=KEY, how="left").fillna({c: 0.0 for c in ncols}), c_) for u, c_ in us]
        ucols = ucols + ncols
    sc = StandardScaler().fit(us[0][0][ucols].values)
    tr, va, tst = [(sc.transform(u[ucols].values), u["label_bin"].values, u[KEY].reset_index(drop=True)) for u, _ in us]
    fit = T._fit_lgbm if T.BASE.get(family, family) == "lgbm" else T._fit_xgb
    pred, info = fit(cfg, tr, va, a.seed, a.threads)
    info["n_features"] = len(ucols)
    return (va[2].assign(y_true=va[1], p_attack=pred(va[0])), tst[2].assign(y_true=tst[1], p_attack=pred(tst[0])), info)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--family", required=True, choices=["lp", "lgbm", "xgb", "lgbm_nbr", "xgb_nbr"])
    p.add_argument("--graph", choices=list(T.GRAPHS))
    p.add_argument("--variant")
    p.add_argument("--trial", type=int, help="uzlasi yerine bu deneme numarasi (tune-out'taki arama uzayindan; E10 icin CPM_SEARCH_SPACE=e10)")
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--drop-cons", action="store_true")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--tune-out", default=str(Path(__file__).resolve().parent.parent / "results_r1" / "e9"))
    p.add_argument("--out", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--cache-dir")
    a = p.parse_args(argv)
    T._setup(a.threads)
    cache_dir = Path(a.cache_dir) if a.cache_dir else Path.home() / ".cache" / "cpmbench"
    base = Path(a.out) / a.name / f"s{a.seed}"
    if base.with_suffix(".json").exists():
        return
    base.parent.mkdir(parents=True, exist_ok=True)
    k = a.trial if a.trial is not None else T.consensus_trial(a.tune_out, a.family)[0]
    cfg = dict(T.sample_configs(a.family)[k])
    if a.graph:
        cfg["graph"] = a.graph
    if a.variant:
        cfg["variant"] = a.variant
    t0 = time.time()
    split = T.load_split(a.dataset, a.seed, cache_dir)
    if a.family == "lp":
        val, test, info = run_lp(cfg, a, split, cache_dir)
    else:
        val, test, info = run_tab(a.family, cfg, a, split, cache_dir)
    thr, vf1 = T.best_threshold(val["y_true"].values, val["p_attack"].values)
    test["y_pred"] = (test["p_attack"] >= thr).astype(int)
    test.to_csv(base.with_suffix(".test.csv.gz"), index=False)
    res = {"name": a.name, "family": a.family, "seed": a.seed, "trial": k, "config": cfg, "shuffle": a.shuffle,
           "drop_cons": a.drop_cons, "dataset": a.dataset, "val_F1": vf1, "threshold": thr,
           "test_F1": float(f1_score(test["y_true"], test["y_pred"], zero_division=0)), "n_test_units": len(test),
           "pos_rate_test": float(test["y_true"].mean()), "secs": round(time.time() - t0, 1), **info}
    base.with_suffix(".json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
