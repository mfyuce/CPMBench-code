# R1 graf denetimi: saldiri tipine gore F1/recall (mevcut test tahminlerinden; egitim ve GPU yok).
# Birim = (senaryo, istasyon, pencere); saldiri basina metrik = o saldiri tipinin senaryolarindaki TUM birimler (eval_unit.per_attack_unit_f1 ile ayni).
# Senaryonun saldiri tipi = ann dosyasindaki en sik saldiri etiketi.
# python graf_saldiri_f1.py --out ../results_r1/graf_saldiri
import argparse, json, re, itertools
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from e9_sig import corrected_t

R = Path.home() / "cpmbench_r1"
ATT = ["ghost_vehicle", "position_falsification", "object_pos_falsification", "replay", "sybil", "coordinated_fdi"]
TAG = dict(zip(ATT, ["T1", "T2", "T3", "T4", "T5", "T6"]))
SEEDS = [42, 43, 44, 45, 46]
LAB = re.compile(r'"label": "([^"]+)"')
KEY = ["scenario_id", "station_id", "window"]


def scen_attack(ds, sids, cache):
    out = {}
    for s in sids:
        k = f"{ds.name}/{s}"
        if k not in cache:
            c = Counter(x for x in LAB.findall(open(ds / f"{s}.ann.jsonl").read()) if x != "benign")
            cache[k] = c.most_common(1)[0][0] if c else "benign_only"
        out[s] = cache[k]
    return out


def counts(d):
    d = d.assign(tp=(d.y_true == 1) & (d.y_pred == 1), fp=(d.y_true == 0) & (d.y_pred == 1), fn=(d.y_true == 1) & (d.y_pred == 0))
    return d.groupby("scenario_id")[["tp", "fp", "fn"]].sum()


def f1c(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else 0.0


def table(arms, ds, cache, name, out, pairs):
    """arms: ad -> {tohum: DataFrame(KEY,y_true,y_pred)}"""
    sids = sorted({s for a in arms.values() for d in a.values() for s in d.scenario_id.unique()})
    sa = scen_attack(ds, sids, cache)
    rows, cnt = [], {}
    for a, per in arms.items():
        for s, d in per.items():
            d = d.assign(att=d.scenario_id.map(sa))
            for g in ATT + ["ALL"]:
                m = d if g == "ALL" else d[d.att == g]
                c = counts(m)
                tp, fp, fn = c.tp.sum(), c.fp.sum(), c.fn.sum()
                rows.append(dict(arm=a, seed=s, attack=g, F1=f1c(tp, fp, fn), recall=tp / (tp + fn) if tp + fn else np.nan,
                                 n_scen=m.scenario_id.nunique(), n_pos=int(tp + fn)))
                cnt[(a, s, g)] = c
    r = pd.DataFrame(rows)
    r.to_csv(out / f"{name}_tohum.csv", index=False)
    summ = r.groupby(["arm", "attack"]).agg(F1=("F1", "mean"), F1_std=("F1", "std"), recall=("recall", "mean"),
                                           recall_std=("recall", "std"), n=("seed", "count"), n_scen=("n_scen", "mean")).reset_index()
    summ.to_csv(out / f"{name}_ozet.csv", index=False)
    prow = []
    rng = np.random.default_rng(0)
    for A, B in pairs:
        if A not in arms or B not in arms:
            continue
        for g in ATT + ["ALL"]:
            ds_, boot = [], 0
            seeds = [s for s in SEEDS if s in arms[A] and s in arms[B]]
            for s in seeds:
                ca, cb = cnt[(A, s, g)], cnt[(B, s, g)].reindex(cnt[(A, s, g)].index).fillna(0)
                ds_.append(f1c(*ca.sum().values) - f1c(*cb.sum().values))
                w = rng.multinomial(len(ca), np.full(len(ca), 1 / len(ca)), size=1000)
                fa = [2 * (w @ ca.tp.values) / np.maximum(2 * (w @ ca.tp.values) + w @ ca.fp.values + w @ ca.fn.values, 1)][0]
                fb = [2 * (w @ cb.tp.values) / np.maximum(2 * (w @ cb.tp.values) + w @ cb.fp.values + w @ cb.fn.values, 1)][0]
                boot = boot + (fa - fb) / len(seeds)
            d = np.array(ds_)
            nt = int(r[(r.arm == A) & (r.attack == g)].n_scen.mean())
            t, p = corrected_t(d, 352, max(nt, 1)) if len(d) > 2 else (np.nan, np.nan)
            prow.append(dict(A=A, B=B, attack=g, dF1=d.mean(), std=d.std(ddof=1), boot_lo=np.percentile(boot, 2.5), boot_hi=np.percentile(boot, 97.5),
                             A_better=int((d > 0).sum()), n_seed=len(d), corr_t=t, p=p))
    pd.DataFrame(prow).to_csv(out / f"{name}_fark.csv", index=False)
    return summ


def gk_arms(root, ds):
    arms = {}
    for d in sorted(p for p in (root).iterdir() if p.is_dir() and p.name.startswith("main_")):
        for s in SEEDS:
            f = d / f"s{s}.test.csv.gz"
            if f.exists():
                arms.setdefault(d.name, {})[s] = pd.read_csv(f)[KEY + ["y_true", "y_pred"]]
    return arms


def e10_arms(root):
    sel = json.load(open(root / "secim.json"))["secim"]
    arms, info = {}, []
    for k, v in sel.items():
        fam, s = v["family"], v["seed"]
        f = root / fam / f"s{s}" / f"t{v['trial']:02d}.test.csv.gz"
        d = pd.read_csv(f)
        d["y_pred"] = (d.p_attack >= v["threshold"]).astype(int)
        arms.setdefault(fam, {})[s] = d[KEY + ["y_true", "y_pred"]]
        info.append(dict(family=fam, seed=s, trial=v["trial"], graph=v["config"].get("graph"), conv=v["config"].get("conv"), thr=v["threshold"]))
    return arms, pd.DataFrame(info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=R / "results_r1/graf_saldiri")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cache = {}
    gk = gk_arms(R / "results_r1/graf_kontrol", None)
    P = [("main_lp_perc", b) for b in ("main_lp_perc_shuf", "main_lp_noedges", "main_lp_prox", "main_lp_prox_shuf", "main_lp_perc_nocons", "main_lgbm", "main_lgbm_nbr")] + \
        [("main_lp_prox", "main_lp_prox_shuf"), ("main_lp_prox", "main_lp_noedges"), ("main_lp_prox", "main_lp_prox_nocons"),
         ("main_lp_noedges", "main_lp_noedges_nocons"), ("main_lp_perc", "main_lp_noedges_nocons"), ("main_lgbm_nbr", "main_lgbm")]
    table(gk, R / "e1_v3/v3_t3fix", cache, "graf_kontrol", a.out, P)
    e, info = e10_arms(R / "results_r1/e10")
    info.to_csv(a.out / "e10_secilen.csv", index=False)
    table(e, R / "e1_v3/v4", cache, "e10", a.out, [("lp", "lgbm"), ("lp", "lgbm_nbr"), ("lp", "xgb"), ("lgbm_nbr", "lgbm")])
    print("bitti", a.out)
