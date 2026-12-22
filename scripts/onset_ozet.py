"""
Rastgele baslangic deneyinin puanlamasi: birim = (senaryo, istasyon, 1 s pencere), pencere >= 6. Esik e9_tune rerun'un
sectigi (tum dogrulama birimleri). Tohum basina F1, saldiri basina F1, saldirisiz senaryolarda yanlis alarm orani; replay duyarliligi
baslangictan sonraki ilk 5 s ve sonrasi ayri; baslangictan once saldirganin isaretlenme orani. Fark: LP - LightGBM ve LP - LightGBM+komsu, duzeltilmis eslesmis t (e9_sig.corrected_t).

  python scripts/onset_ozet.py --sel M/sonuc/sel --manifest M/v3_onset/manifest.csv --out M/ozet
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd                                            # noqa: E402
from sklearn.metrics import f1_score                           # noqa: E402

from e9_sig import corrected_t                                 # noqa: E402
from inject_offline import WARMUP_TICKS                        # noqa: E402

AD = {"lp": "LP-GNN", "lgbm": "LightGBM", "lgbm_nbr": "LightGBM+komsu"}
W0 = WARMUP_TICKS // 10 + 1
ILK = 50                                                       # tik


def olc(t, man):
    t = t[t["window"] >= W0]
    tip = t["scenario_id"].map(man["attack_type"])
    r = {"n": len(t), "F1": f1_score(t["y_true"], t["y_pred"])}
    for k in sorted(set(tip) - {"benign_only"}):
        x = t[tip == k]
        r[k] = f1_score(x["y_true"], x["y_pred"], zero_division=0)
    x = t[tip != "sybil"]
    r["F1_sybilsiz"] = f1_score(x["y_true"], x["y_pred"])      # Sybil senaryolari disinda genel F1
    r["FPR_saldirisiz"] = t.loc[tip == "benign_only", "y_pred"].mean()
    x = t[(tip == "replay") & (t["y_true"] == 1)]
    ilk = 10 * x["window"] < x["scenario_id"].map(man["onset"]).astype(float) + ILK
    r["replay_duyarlilik_ilk5s"], r["replay_duyarlilik_sonra"] = x.loc[ilk, "y_pred"].mean(), x.loc[~ilk, "y_pred"].mean()
    r["n_replay_ilk5s"], r["n_replay_sonra"] = int(ilk.sum()), int((~ilk).sum())
    once = t[10 * t["window"] < t["scenario_id"].map(man["onset"]).astype(float)]     # butunuyle baslangictan onceki pencereler
    sal = pd.Series([str(i) in str(man.at[s, "attacker_ids"]).split() for s, i in zip(once["scenario_id"], once["station_id"])], index=once.index, dtype=bool)
    assert not once["y_true"].any()
    r["once_isaret_saldirgan"], r["once_isaret_durust"] = once.loc[sal, "y_pred"].mean(), once.loc[~sal, "y_pred"].mean()
    r["n_once_saldirgan"] = int(sal.sum())
    return r


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sel", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--n-train", type=int, default=352)
    p.add_argument("--n-test", type=int, default=77)
    a = p.parse_args(argv)
    man = pd.read_csv(a.manifest).set_index("scenario_id")
    if "onset" not in man:
        man["onset"] = WARMUP_TICKS
    rows = []
    for s in a.seeds:
        ref = None
        for m, ad in AD.items():
            t = pd.read_csv(a.sel / f"s{s}" / f"pred_units_{ad}_ayarli.csv.gz")
            k = t[["scenario_id", "station_id", "window", "y_true"]].sort_values(["scenario_id", "station_id", "window"]).reset_index(drop=True)
            assert ref is None or k.equals(ref), f"s{s} {m}: birimler farkli"
            ref = k
            rows.append({"seed": s, "model": m, **olc(t, man)})
    d = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    d.round(4).to_csv(a.out / "tohum.csv", index=False)
    say = [c for c in d.columns if c not in ("seed", "model") and not c.startswith("n")]
    print(d.groupby("model")[say].agg(["mean", "std"]).round(3).T.to_string())
    f = []
    for m in ("lgbm", "lgbm_nbr"):
        for c in say:
            x = (d[d["model"] == "lp"].set_index("seed")[c] - d[d["model"] == m].set_index("seed")[c]).values
            f.append({"fark": f"lp - {m}", "olcut": c, "ort": x.mean(), "p": corrected_t(x, a.n_train, a.n_test)[1], "tohumlar": x.round(3).tolist()})
    f = pd.DataFrame(f).round(4)
    f.to_csv(a.out / "fark.csv", index=False)
    print(f.to_string())


if __name__ == "__main__":
    main()
