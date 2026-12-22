"""makale_tablolar.py: satir bulma, hucre degistirme ve birim tahminlerinden kurulan tablolar (sentetik)."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import makale_tablolar as M  # noqa: E402

TEX = r"""once
\label{tab:x}
\begin{tabular}{lcc}
 & a & b \\
\midrule
LightGBM & 1 & -- \\
LightGBM+nbr & 2 & \pend{K1} \\
\bottomrule
\end{tabular}
\label{tab:y} LightGBM & 9 & 9 \\"""


def test_isle():
    yeni, fark = M.isle(TEX, "tab:x", [("LightGBM ", ["7", None]), ("LightGBM+nbr", ["2", "0.9"])])
    assert "LightGBM & 7 & -- \\\\" in yeni and "LightGBM+nbr & 2 & 0.9 \\\\" in yeni
    assert yeni.endswith(r"LightGBM & 9 & 9 \\") and len(fark) == 2
    with pytest.raises(ValueError):
        M.isle(TEX, "tab:x", [("XGBoost", ["1", "2"])])           # satir yok
    with pytest.raises(ValueError):
        M.isle(TEX, "tab:x", [("LightGBM ", ["1"])])               # hucre sayisi


@pytest.fixture
def kaynak(tmp_path):
    rng = np.random.default_rng(0)
    tip = ["benign_only"] + list(M.ATT.values())
    man = pd.DataFrame([{"scenario_id": f"s{i:05d}", "attack_type": tip[i % 7], "attacker_ratio": 0.0 if i % 7 == 0 else [0.125, 0.25, 0.5][i % 3],
                         "n_records": 7200, "n_attack_records": 0 if i % 7 == 0 else 100} for i in range(210)])
    sc = man[["scenario_id"]].assign(town=[["Town04", "Town05", "Town10HD"][i // 7 % 3] for i in range(210)],
                                     weather=[["ClearNoon", "ClearSunset", "CloudyNoon", "CloudySunset", "WetNoon"][i // 7 % 5] for i in range(210)])
    man.to_csv(tmp_path / "manifest.csv", index=False)
    sc.to_csv(tmp_path / "scenarios.csv", index=False)
    for s in M.SEEDS:
        d = tmp_path / "v3" / "sel" / f"s{s}"
        d.mkdir(parents=True)
        for m in M.UC + ["XGBoost_ayarli", "XGBoost+komsu_ayarli"]:
            u = man[["scenario_id", "attack_type"]].merge(pd.DataFrame({"station_id": range(4)}), how="cross").assign(window=0)
            u["y_true"] = ((u.attack_type != "benign_only") & (u.station_id == 0)).astype(int)
            u["y_pred"] = np.where(rng.random(len(u)) < 0.1, 1 - u.y_true, u.y_true)
            u["p_attack"] = u.y_pred * 0.8 + 0.1
            u.drop(columns="attack_type").to_csv(d / f"pred_units_{m}.csv.gz", index=False)
    import e6_stats
    e6_stats.main(["--runs", *[str(tmp_path / "v3" / "sel" / f"s{s}") for s in M.SEEDS], "--ref", "LightGBM_ayarli", "--bootstrap", "5",
                   "--out", str(tmp_path / "v3" / "e6")])
    return M.Kaynak(argparse.Namespace(sonuc=tmp_path, manifest=tmp_path / "manifest.csv", scenarios=tmp_path / "scenarios.csv", gnn=[]))


def test_birim_tablolari(kaynak):
    from sklearn.metrics import f1_score
    s4 = dict(M.t_s4(kaynak))
    d = pd.concat(kaynak.pred("LP-GNN_ayarli").values())
    x = d[d.attack_type == "replay"]
    assert sum(int(v.replace("{,}", "")) for v in s4["T4 "][:4]) == len(x)
    assert s4["Benign-only"][0] == "0" and s4["Benign-only"][2] == "0"
    s6 = dict(M.t_s6(kaynak))
    assert len(s6) == 17
    v = [f1_score(y.y_true, y.y_pred) for y in (p[p.town == "Town05"] for p in kaynak.pred("LightGBM_ayarli").values())]
    assert s6["Town05 "][2] == M.ms(np.mean(v), np.std(v, ddof=1))
    s7 = dict(M.t_s7(kaynak))
    v = [f1_score(p.y_true, p.y_pred) for p in kaynak.pred("LP-GNN_ayarli").values()]
    assert s7["LP-GNN"][0] == M.ms(np.mean(v), np.std(v, ddof=1))


def test_makaledeki_satirlar_bulunur(kaynak):
    ppr = Path(__file__).resolve().parents[2] / "cpmbench_ppr" / "supplement.tex"
    if not ppr.exists():
        pytest.skip("makale deposu yok")
    tex = ppr.read_text()
    for label, fn in (("tab:S4", M.t_s4), ("tab:S6", M.t_s6), ("tab:S7", M.t_s7)):
        yeni, fark = M.isle(tex, label, list(fn(kaynak)))
        assert fark and yeni.count("\\\\") == tex.count("\\\\")


def test_sinif_tablosu(kaynak, tmp_path):
    ppr = Path(__file__).resolve().parents[2] / "cpmbench_ppr" / "main.tex"
    if not ppr.exists():
        pytest.skip("makale deposu yok")
    (tmp_path / "sayim").mkdir()
    pd.DataFrame({"attack_type": ["benign_only", *M.ATT.values()], "scenarios": 9.2, "units": 6697.6, "positive": 1.0}).to_csv(
        tmp_path / "sayim" / "test_birimleri_saldiri_ort.csv", index=False)
    satir = dict(M.t_classes(kaynak))
    assert satir["T4 "] == ["30", "216{,}000", "3{,}000", "9.2", "6{,}698"]
    M.isle(ppr.read_text(), "tab:classes", list(satir.items()))
