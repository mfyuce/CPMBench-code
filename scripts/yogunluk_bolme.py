"""R1 hakem 2-9: (1) bolme dengesi (tur, oran), (2) F1'in nesne yogunluguna gore kirilimi.
Yeni egitim yok; ayarli dedektorlerin var olan birim tahminleri kullanilir.
Yogunluk = senaryoda DURUST istasyonlarin mesaj basina ortalama nesne sayisi (sahte nesne eklenmez).
Kullanim: yogunluk_bolme.py ARSIV_DATA_v3_r1 CIKTI_DIZINI"""
import json, lzma, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd

KOK = Path(__file__).resolve().parents[1] / "results/r1"
V3, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SEEDS = range(42, 47)
KAYNAK = {"LP-GNN": "fren_uyum/fren/s{}/pred_units_LP-GNN.csv.gz",
          "LightGBM": "replay_lag/base/s{}/pred_units_LightGBM.csv.gz",
          "LightGBM+nbr": "fren_uyum/fren/s{}/pred_units_LightGBM+komsu.csv.gz"}

def yogunluk(sid_att):
    sid, att = sid_att
    n = k = 0
    ann = lzma.open(V3 / f"{sid}.ann.jsonl.xz", "rt")
    with lzma.open(V3 / f"{sid}.jsonl.xz", "rt") as f, ann:
        for l in f:
            r = json.loads(l); a = json.loads(next(ann))
            ts = a.get("trueStationID", r["stationID"])
            if (ts if ts is not None else r["stationID"]) in att: continue
            n += r["numberOfPerceivedObjects"]; k += 1
    return sid, n / k, k

def f1(d):
    tp = ((d.y_true == 1) & (d.y_pred == 1)).sum()
    return 2 * tp / max(1, (d.y_true == 1).sum() + (d.y_pred == 1).sum())

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(V3 / "manifest.csv")
    att = [{int(x) for x in str(v).split()} if isinstance(v, str) else (set() if pd.isna(v) else {int(v)}) for v in m.attacker_ids]
    ara = OUT / "senaryo_yogunluk.csv"
    if ara.exists():                                             # yeniden kosuda xz okumasi (dakikalar) atlanir; silinirse yeniden hesaplanir
        y = pd.read_csv(ara)[["scenario_id", "nesne", "mesaj"]]
    else:
        with Pool(6) as p:
            y = pd.DataFrame(p.map(yogunluk, list(zip(m.scenario_id, att)), chunksize=8), columns=["scenario_id", "nesne", "mesaj"])
    m = m.merge(y); m["dilim"] = pd.qcut(m.nesne, 3, labels=["dusuk", "orta", "yuksek"])
    m.to_csv(OUT / "senaryo_yogunluk.csv", index=False)
    print(m.groupby("dilim", observed=True).nesne.agg(["min", "max", "mean", "size"]).round(2))
    print(pd.crosstab(m.dilim, m.attack_type))
    B, R = [], []
    for s in SEEDS:
        sc = np.array(sorted(m.scenario_id)); np.random.RandomState(s).shuffle(sc)
        n = len(sc); a, b = int(n * .70), int(n * .15)
        parca = {**{x: "train" for x in sc[:a]}, **{x: "val" for x in sc[a:a+b]}, **{x: "test" for x in sc[a+b:]}}
        q = m.assign(parca=m.scenario_id.map(parca), seed=s); B.append(q)
        test = set(sc[a+b:])
        for ad, yol in KAYNAK.items():
            d = pd.read_csv(KOK / yol.format(s)); assert set(d.scenario_id) == test, (ad, s)
            d = d.merge(m[["scenario_id", "dilim", "attack_type"]])
            for g, h in [("hepsi", d)] + list(d.groupby("dilim", observed=True)):
                R.append((s, ad, g, h.scenario_id.nunique(), f1(h)))
                R.append((s, ad, f"{g}|T4 haric", h[h.attack_type != "replay"].scenario_id.nunique(), f1(h[h.attack_type != "replay"])))
    B = pd.concat(B)
    B.pivot(index="scenario_id", columns="seed", values="parca").to_csv(OUT / "bolmeler.csv")
    R = pd.DataFrame(R, columns=["seed", "dedektor", "dilim", "senaryo", "f1"])
    t = B.groupby(["parca", "attack_type", "seed"]).size().unstack(fill_value=0); t.to_csv(OUT / "bolme_tur.csv")
    o = B[B.attacker_ratio > 0].groupby(["parca", "attacker_ratio", "seed"]).size().unstack(fill_value=0); o.to_csv(OUT / "bolme_oran.csv")
    z = B[(B.parca == "test") & (B.attacker_ratio > 0)].groupby(["attack_type", "attacker_ratio", "seed"]).size().unstack(fill_value=0); z.to_csv(OUT / "bolme_test_tur_oran.csv")
    R.to_csv(OUT / "yogunluk_f1_tohum.csv", index=False)
    print(t.to_string()); print(o.to_string()); print("test tur x oran en az/en cok", z.values.min(), z.values.max())
    g = R.groupby(["dedektor", "dilim"]).agg(sen=("senaryo", "mean"), ort=("f1", "mean"), sd=("f1", "std")).round(3)
    g.to_csv(OUT / "yogunluk_f1_ozet.csv"); print(g.to_string())
