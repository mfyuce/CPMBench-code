"""
Sabit 5 s baslangicinin dedektore sizan payi. Yayimlanan zaman ozellik degildir, ama gecmis tutan ozellikler (gecikmeli fark, birikimli ortalama,
LP-GNN'in dugum durumu) "istasyon isinmada da vardi" bilgisini tasiyabilir: Sybil takma adi hep 50. tikte belirir (wide_probe s_first_t).
Karsilastirma: tam = normal veri; kesik = her istasyonun gecmisi 51. tikte baslar (egitim, dogrulama, sinama), yani takma adla durust istasyon
esit yasta. Yapilandirma secim.json'dan, YENIDEN AYAR YOK; puanlama iki kolda da ayni birimler (pencere >= 6). Kesik kol T2-T4'un
baslangic sicramasini da siler: oradaki dusus kimlik yasindan degil, baslangic anina dayanmaktan gelir. Veriyi degistirmez.

  python scripts/isinma_probe.py --data N/veri/v4_r1 --sonuc N/sonuc/v4 --seeds 42 43 44 45 46 --out N/sonuc/isinma_v4.csv [--lp]
--lp: kesik LP-GNN'i de egitir (tohum basina bir egitim); tam kol sel/ altindaki hazir tahminden okunur.
--aileler lgbm_nbr: komsuluk ozetli LightGBM. Ozet yalniz o pencerenin anlik goruntusundendir (nbr_features), gecmis tasimaz; kesik kolda
pencere >= 6 satirlari kesik LP'nin dugum girdisiyle aynidir.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd                                            # noqa: E402

import e9_tune as T                                            # noqa: E402
from eval_unit import per_attack_unit_f1, scenario_attack_types  # noqa: E402
from inject_offline import WARMUP_TICKS                        # noqa: E402
from plausibility import PLAUS_COLS                            # noqa: E402

KIN = PLAUS_COLS[:5]                 # onceki mesaja bakan ozellikler; istasyonun ilk mesajinda 0
W0 = WARMUP_TICKS // 10 + 1          # pencere 6 = 51..60. tikler


def kes(df):
    d = df[df["timestep"] > WARMUP_TICKS].copy()
    ilk = d["timestep"] == d.groupby(["scenario_id", "station_id"])["timestep"].transform("min")
    d.loc[ilk, [c for c in KIN if c in d.columns]] = 0.0
    return d


def kes_dizi(seqs):
    return [dict(q, snapshots=[s for s in q["snapshots"] if int(s.ts) > WARMUP_TICKS]) for q in seqs]


def puanla(test, pred, tip):
    from sklearn.metrics import f1_score
    m = (test["window"] >= W0).values
    t, p = test[m], pred[m]
    r = per_attack_unit_f1(t["y_true"], p, t["scenario_id"].map(tip), sorted(set(tip) - {"benign_only"}))
    return {"n": int(m.sum()), "F1": round(f1_score(t["y_true"], p), 4), **{k: v for k, v in r.items() if not k.endswith("_recall")}}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--sonuc", type=Path, required=True, help="secim.json ve sel/ iceren dizin")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "cpmbench")
    p.add_argument("--lp", action="store_true")
    p.add_argument("--aileler", nargs="+", default=["lgbm"], choices=["lgbm", "lgbm_nbr"])
    a = p.parse_args(argv)
    T._setup(a.threads)
    sec = json.loads((a.sonuc / "secim.json").read_text())["secim"]
    asil, rows, nbr = T.gnn_data, [], None
    if "lgbm_nbr" in a.aileler:
        from nbr_features import nbr_table
        nbr = nbr_table(a.data, a.cache_dir)
    a.out.parent.mkdir(parents=True, exist_ok=True)

    def ekle(s, model, kol, test, pred):
        rows.append({"seed": s, "model": model, "kol": kol, **puanla(test, pred, tip)})
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(a.out, index=False)

    for s in a.seeds:
        tam = T.load_split(a.data, s, a.cache_dir)
        tip = scenario_attack_types(pd.concat([d[["scenario_id", "label_str"]] for d in tam]))
        kesik = [kes(d) for d in tam]
        for aile in a.aileler:
            cfg = sec[f"{aile}_s{s}"]["config"]
            for kol, sp in (("tam", tam), ("kesik", kesik)):
                val, test, _ = T.run_tabular(aile, cfg, sp, s, a.threads, nbr)
                val = val[val["window"] >= W0]
                th = esik(val)
                ekle(s, aile, kol, test, (test["p_attack"] >= th).astype(int))
        if a.lp:
            t = pd.read_csv(a.sonuc / "sel" / f"s{s}" / "pred_units_LP-GNN_ayarli.csv.gz")
            ekle(s, "lp", "tam", t, t["y_pred"])
            cfg = sec[f"lp_s{s}"]["config"]

            def kesik_veri(dataset, split, graph, cache_dir):
                import train_eval as te
                from feature_extractor import FEATURE_COLS
                mode, prox = T.GRAPHS[graph]
                q = [kes_dizi(te.load_gnn_sequences(Path(dataset), d["scenario_id"].unique().tolist(), FEATURE_COLS, edge_mode=mode,
                                                    proximity_threshold_m=prox, cache_dir=cache_dir)) for d in split]
                st = te.normalize_gnn_sequences(q[0])
                for x in q[1:]:
                    te.normalize_gnn_sequences(x, stats=st)
                return q
            T.gnn_data = kesik_veri
            try:
                val, test, _ = T.run_lp(cfg, a.data, tam, s, a.cache_dir)
            finally:
                T.gnn_data = asil
            ekle(s, "lp", "kesik", test, (test["p_attack"] >= esik(val)).astype(int))
    d = pd.DataFrame(rows)
    print(d.groupby(["model", "kol"]).mean(numeric_only=True).drop(columns="seed").round(3).T.to_string())


def esik(val):
    r = T.best_threshold(val["y_true"].values, val["p_attack"].values)
    return r[0] if isinstance(r, tuple) else r


if __name__ == "__main__":
    main()
