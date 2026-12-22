"""
E3: tek tahmin birimi — (senaryo, istasyon, 1 s pencere) — tum modeller icin.

Pencere w = (timestep + 9) // 10, yani GNN anlik goruntusu ts = 10w'nin kapsadigi ticks (10w-9 .. 10w).
Etiket = pencerede istasyonun saldiri etiketli mesaji var mi. Mesaj yoksa birim yok (sessiz istasyon).
Sybil takma adlari kendi istasyon kimlikleriyle ayri birimdir.
Sensor deneyi (S1 4.3): 38 gonderenli hucrede de yalniz 8 cekirdek arac (ve takma adlari) birimdir; oburlerinin mesajlari
ozelliklere ve grafa girer, puana ve kayba girmez (`annotations.core_stations`). Isinma (ilk 5 s) mesajlari benign etiketlidir.
Saldiri basina metrik: o saldiri tipinin senaryolarindaki TUM birimler (benign istasyonlar dahil); GNN ile ayni.

Tablosal modellere GNN'in tum gecmisine karsilik ayni ufukta baglam: pencere ortalamasi + 1 ve 5 pencere
gecikme farki + kumulatif gecmis ortalamasi.
"""

from typing import List, Tuple

import numpy as np
import pandas as pd

STRIDE = 10
LAGS = (1, 5)
KEY = ["scenario_id", "station_id", "window"]


def scenario_attack_types(df: pd.DataFrame) -> pd.Series:
    """scenario_id -> saldiri tipi (benign-only senaryolar 'benign_only')."""
    att = df.loc[df["label_str"] != "benign"].groupby("scenario_id")["label_str"].agg(
        lambda s: s.value_counts().idxmax())
    out = pd.Series("benign_only", index=pd.Index(df["scenario_id"].unique(), name="scenario_id"))
    out.loc[att.index] = att
    return out


def make_units(df: pd.DataFrame, feature_cols: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    """CPM satirlari -> birim satirlari. Doner (units, unit_feature_cols)."""
    d = (df[df["core"].astype(bool)] if "core" in df else df)[["scenario_id", "station_id", "timestep", "label_bin"] + list(feature_cols)].copy()
    d["window"] = (d["timestep"] + STRIDE - 1) // STRIDE
    g = d.groupby(KEY, sort=True)
    u = g[list(feature_cols)].mean()
    u["label_bin"] = g["label_bin"].max()
    u = u.reset_index()
    gs = u.groupby(["scenario_id", "station_id"], sort=False)
    cols = list(feature_cols)
    out_cols = list(cols)
    for k in LAGS:
        lagged = gs[cols].shift(k)
        dk = (u[cols] - lagged).fillna(0.0)
        dk.columns = [f"d{k}_{c}" for c in cols]
        u = pd.concat([u, dk], axis=1)
        out_cols += list(dk.columns)
    cum = gs[cols].expanding().mean().reset_index(level=[0, 1], drop=True).sort_index()
    cum.columns = [f"cum_{c}" for c in cols]
    u = pd.concat([u, cum], axis=1)
    out_cols += list(cum.columns)
    sat = scenario_attack_types(df)
    u["scenario_attack"] = u["scenario_id"].map(sat).values
    return u, out_cols


def per_attack_unit_f1(y_true, y_pred, scenario_attack, attack_types) -> dict:
    from sklearn.metrics import f1_score, recall_score
    res = {}
    y_true, y_pred, scenario_attack = map(np.asarray, (y_true, y_pred, scenario_attack))
    for a in attack_types:
        m = scenario_attack == a
        if m.sum() == 0:
            continue
        res[a] = round(f1_score(y_true[m], y_pred[m], zero_division=0), 4)
        res[a + "_recall"] = round(recall_score(y_true[m], y_pred[m], zero_division=0), 4)
    m = scenario_attack == "benign_only"
    if m.sum():
        res["benign_only_FPR"] = round(float(np.mean(y_pred[m] == 1)), 4)
    return res
