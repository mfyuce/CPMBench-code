"""
Y14 yeniden kosusunun sonuclarini makale tablolarina isler (main.tex, supplement.tex). Elle sayi aktarimi yerine.

Her tablo \\label'i, her satir ilk sutunun metniyle bulunur; yalniz sayi hucreleri degisir. Bulunamayan satir hata verir, kaynagi henuz
olmayan tablo atlanir ve listelenir. Duz metindeki sayilar DEGISMEZ: --cumle ile yeni degerleri basilir, elle islenir.

  python scripts/makale_tablolar.py --sonuc e15_r1/sonuc --manifest e15_r1/veri/v3_r1/manifest.csv --scenarios scenarios.csv \\
      --gnn e15_r1/gnn_cpu e15_r1/gnn_o --tex ../cpmbench_ppr [--yaz] [--cumle]
--yaz olmadan yalniz fark basilir.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from e9_sig import corrected_t

SEEDS = [42, 43, 44, 45, 46]
UC = ["LP-GNN_ayarli", "LightGBM_ayarli", "LightGBM+komsu_ayarli"]
ATT = {"T1": "ghost_vehicle", "T2": "position_falsification", "T3": "object_pos_falsification", "T4": "replay", "T5": "sybil", "T6": "coordinated_fdi"}


def ms(m, s):
    return f"${m:.3f}\\pm{s:.3f}$"


def bin_(n):
    return f"{int(round(n)):,}".replace(",", "{,}")


def g(x):
    return f"{round(x, 1):g}"


class Kaynak:
    """Sonuc dizini; eksik dosya FileNotFoundError verir (o tablo atlanir)."""

    def __init__(self, a):
        self.o, self.a = a.sonuc, a
        self._pred = {}

    def csv(self, *p, **k):
        return pd.read_csv(self.o.joinpath(*p), **k)

    def f1(self, veri, aile):
        return {s: json.loads((self.o / veri / "sel" / f"s{s}" / f"{aile}.json").read_text())["test_F1"] for s in SEEDS}

    def k4(self, veri="v3"):
        return self.csv(veri, "k4_saldiri.csv").set_index(["model", "attack"])

    def ozet(self):
        t = self.csv("varsayilan_ozet", "r1_seeds_ozet.csv")
        return t.set_index(["bolum", "ad"])

    def gnn(self, ad):
        for d in self.a.gnn:
            fs = [d / f"{ad}_s{s}.json" for s in SEEDS]
            if all(f.exists() for f in fs):
                return {s: json.loads(f.read_text())["F1"] for s, f in zip(SEEDS, fs)}
        raise FileNotFoundError(f"{ad}_s42..46.json (--gnn)")

    def pred(self, model, veri="v3"):
        if (veri, model) not in self._pred:
            man = pd.read_csv(self.a.manifest).merge(pd.read_csv(self.a.scenarios)[["scenario_id", "town", "weather"]], on="scenario_id")
            self._pred[veri, model] = {s: pd.read_csv(self.o / veri / "sel" / f"s{s}" / f"pred_units_{model}.csv.gz").merge(
                man[["scenario_id", "attack_type", "attacker_ratio", "town", "weather"]], on="scenario_id", validate="m:1") for s in SEEDS}
        return self._pred[veri, model]


def ort(d):
    v = np.array([d[s] for s in SEEDS])
    return ms(v.mean(), v.std(ddof=1))


def coz(s):
    m = re.match(r"([\d.]+) ± ([\d.]+) \(n=5\)", s)
    if not m:
        raise ValueError(f"bes tohum degil: {s}")
    return f"${m[1]}\\pm{m[2]}$"


# ── tablolar: ad -> (satir basi, hucreler); None = o hucreye dokunma ─────────
def t_classes(k):
    man = pd.read_csv(k.a.manifest)
    n = man.groupby("attack_type")[["n_records", "n_attack_records"]].sum()
    b = k.csv("sayim", "test_birimleri_saldiri_ort.csv").set_index("attack_type")
    for bas, a in [("Attack-free", "benign_only")] + [(f"{t} ", a) for t, a in ATT.items()]:
        yield bas, [str((man.attack_type == a).sum()), bin_(n.n_records[a]), bin_(n.n_attack_records[a]), f"{b.scenarios[a]:.1f}", bin_(b.units[a])]


def t_results(k):
    z = k.ozet()["F1"]
    kural = k.csv("kural", "rule_baseline_ozet.csv", index_col=0)
    d = {"Mahalanobis rule": coz(z["ana", "Mahalanobis"]), "Plausibility rules": ms(*kural.loc["test_F1", ["mean", "std"]]),
         "Random Forest": coz(z["ana", "Random Forest"]), "TabNet": coz(z["ana", "TabNet"]), "LightGBM ": coz(z["ana", "LightGBM"]),
         "XGBoost ": coz(z["ana", "XGBoost"]), "LP-GNN": coz(z["E5", "full"])}
    for bas, ad in (("EvolveGCN-O", "evolvegcn_o"), ("EvolveGCN-H-Improved", "evolvegcn_hi"), ("TGN-style", "tgn")):
        d[bas] = ort(k.gnn(ad))
    ay = {"LightGBM ": "lgbm", "XGBoost ": "xgb", "LightGBM+nbr": "lgbm_nbr", "XGBoost+nbr": "xgb_nbr", "LP-GNN": "lp"}
    for bas in list(d) + ["LightGBM+nbr", "XGBoost+nbr"]:
        yield bas, [d.get(bas), ort(k.f1("v3", ay[bas])) if bas in ay else None]


def t_per_attack(k):
    t = k.k4()
    m = UC + ["XGBoost_ayarli"]
    for bas, a in ATT.items():
        yield f"{bas} ", [f"{t.F1[x, a]:.3f}" for x in m]
    yield "FPR, attack-free", [f"{t.FPR[x, 'benign_only']:.3f}" for x in m]


def t_ablation(k):
    z = k.ozet().loc["E5"]
    for bas, ad in (("Full model", "full"), ("No edges", "no_edges"), ("No attention layer", "gru_only"), ("No recurrent state", "gat_only"),
                    ("No edge attributes", "no_edge_attr"), ("Average instead", "mean")):
        p = z.dLPtam_p[ad]
        yield bas, [None, z.F1[ad].split()[0], "--" if ad == "full" else f"{p:.3f}" if p < 0.0995 else f"{p:.2f}"]


def t_realism(k):
    for bas, v in (("Main data", "v3"), ("Perception errors, level 1", "f1"), ("Perception errors, level 2", "f2"), ("Generation rules  ", "cps"),
                   ("Generation rules and level 1", "f1_cps")):
        yield bas, [f"{np.mean(list(k.f1(v, f).values())):.3f}" for f in ("lp", "lgbm", "lgbm_nbr")]


def t_general(k):
    t = k.csv("e8", "e8_ozet.csv").set_index("ayar")
    for bas, a in (("Town04", "holdout_town_Town04"), ("Town05", "holdout_town_Town05"), ("Town10HD", "holdout_town_Town10HD"),
                   ("Attacks 5~s on", "v3_duty55"), ("Two attack types", "v3_mixed"), ("Severity 2", "v3_sev20"), ("Severity 0.5", "v3_sev05")):
        r = t.loc[a]
        y = r["dLP-LightGBM+komsu_lo"] > 0 or r["dLP-LightGBM+komsu_hi"] < 0
        yield bas, [f"{r['LP-GNN']:.3f}" + ("$^{*}$" if y else ""), f"{r['LightGBM']:.3f}", f"{r['LightGBM+komsu']:.3f}"]


def t_receiver(k):
    t = k.csv("alici.csv")
    h = t.groupby(["model", "attack_type"])["ghost_accept"].mean()
    for bas, a in (("T1 phantoms", "T1"), ("T3 displaced", "T3"), ("T6 phantoms", "T6")):
        yield bas, [f"{100 * h[m, ATT[a]]:.1f}" for m in UC]
    t["kayip"] = t.benign_obj_loss * t.n_benign_objs
    s = t.groupby(["model", "run"])[["kayip", "n_benign_objs"]].sum()
    s = (s.kayip / s.n_benign_objs).groupby("model").mean()
    yield "Honest objects lost", [f"{100 * s[m]:.1f}" for m in UC]


def t_rates(k):
    def oku(tur):
        m = re.search(tur + r": ([\d.]+) CPM/s, ([\d.]+) nesne/CPM, <=3 nesne %([\d.]+)", (k.o / "logs" / "cps.log").read_text())
        return [g(float(m[1])), m[2], f"{float(m[3]):.0f}\\%"]
    yield "Main data (every tick)", oku("dense")
    yield "With generation rules", oku("wire")


def t_s2(k):
    b = k.csv("sayim", "test_birimleri_tohum.csv").set_index("seed")
    m = k.csv("sayim", "test_birimleri_saldiri_ort.csv").set_index("attack_type")
    sol = dict(zip(SEEDS, ["benign_only"] + [ATT[f"T{i}"] for i in range(1, 5)]))
    for s, a in sol.items():
        yield f"{s} ", [bin_(b.units[s]), bin_(b.positive[s]), bin_(b.negative[s]), None, f"{m.scenarios[a]:.1f}", bin_(m.units[a])]
    for bas, a in (("\\multicolumn{4}{c}{} & T5", "sybil"), ("\\multicolumn{4}{c}{} & T6", "coordinated_fdi")):
        yield bas, [None, f"{m.scenarios[a]:.1f}", bin_(m.units[a])]


def _f1(d):
    tp = ((d.y_true == 1) & (d.y_pred == 1)).sum()
    return 2 * tp / max((d.y_true == 1).sum() + (d.y_pred == 1).sum(), 1)


def t_s4(k):
    p = {m: pd.concat(k.pred(m).values()) for m in ("LP-GNN_ayarli", "LightGBM+komsu_ayarli")}
    for bas, a in [(t + " ", a) for t, a in ATT.items()] + [("Benign-only", "benign_only")]:
        h = []
        for d in p.values():
            x = d[d.attack_type == a]
            h += [bin_(((x.y_true == y) & (x.y_pred == q)).sum()) for y, q in ((1, 1), (0, 1), (1, 0), (0, 0))]
        yield bas, h


def t_s5(k):
    n = {s: json.loads((k.o / "v3" / "sel" / f"s{s}" / "lp.json").read_text())["n_params"] for s in SEEDS}
    yield "\\quad GRU-only", [None]
    yield "Tuned LP-GNN, split 42 / 43", [" / ".join(bin_(n[s]) for s in (42, 43))]
    yield "Tuned LP-GNN, split 44 / 45 / 46", [" / ".join(bin_(n[s]) for s in (44, 45, 46))]
    for bas, f in (("LightGBM (", "lgbm"), ("LightGBM+nbr", "lgbm_nbr"), ("XGBoost (", "xgb"), ("XGBoost+nbr", "xgb_nbr")):
        b = [json.loads((k.o / "v3" / "sel" / f"s{s}" / f"{f}.json").read_text())["best_iter"] for s in SEEDS]
        yield bas, [f"{bin_(min(b))}--{bin_(max(b))} trees"]


def t_s6(k):
    kat = [(t + " ", "attack_type", a) for t, a in ATT.items()] + [(f"$r={r}$", "attacker_ratio", r) for r in (0.125, 0.25, 0.5)] + \
          [(w + " ", "weather", w) for w in ("ClearNoon", "ClearSunset", "CloudyNoon", "CloudySunset", "WetNoon")] + \
          [(t + " ", "town", t) for t in ("Town04", "Town05", "Town10HD")]
    for bas, sut, v in kat:
        h, n = [], []
        for m in UC:
            d = {s: x[x[sut] == v] for s, x in k.pred(m).items()}
            h.append(ort({s: _f1(x) for s, x in d.items()}))
            n = [x.scenario_id.nunique() for x in d.values()]
        yield bas, [f"{np.mean(n):.1f}"] + h


def t_s7(k):
    t = pd.read_csv(k.o / "v3" / "e6" / "e6_across_runs.csv", header=[0, 1], index_col=0)
    for bas, m in (("LP-GNN", UC[0]), ("LightGBM ", UC[1]), ("XGBoost ", "XGBoost_ayarli"), ("LightGBM+nbr", UC[2]), ("XGBoost+nbr", "XGBoost+komsu_ayarli")):
        yield bas, [ms(t.loc[m, (x, "mean")], t.loc[m, (x, "std")]) for x in ("F1", "AUC", "AP")]


def t_s8(k):
    t = k.k4()
    for x, a in ATT.items():
        for m, ad in zip(UC, ("LP-GNN", "LightGBM", "LightGBM+nbr")):
            r = t.loc[(m, a)]
            yield f"{x} & {ad} ", [None] + [f"{r[c]:.3f} [{r[c + '_lo']:.3f}, {r[c + '_hi']:.3f}]" for c in ("F1", "AUC", "AP")] + \
                [f"{g(r.delay_median_s)} / {g(r.delay_p90_s)}", f"{100 * r.missed_stations:.1f}"]


def t_graph_v4(k):
    t = k.csv("graf_saldiri", "g2_ozet.csv").set_index(["arm", "attack"])
    for bas, c in (("Expected-view graph", "e10g_exp"), ("Perception graph", "e10g_perc"), ("No edges ", "e10g_noedges"), ("Expected, w/o", "e10g_exp_nocons"),
                   ("Perception, w/o", "e10g_perc_nocons"), ("No edges, w/o", "e10g_noedges_nocons")):
        yield bas, [ms(t.F1[c, "ALL"], t.F1_std[c, "ALL"])] + [f"{t.F1[c, ATT[a]]:.3f}" for a in ("T3", "T5", "T6")]


TABLOLAR = {"main.tex": {"tab:classes": t_classes, "tab:results": t_results, "tab:per_attack_f1": t_per_attack, "tab:ablation": t_ablation,
                         "tab:realism": t_realism, "tab:generalisation": t_general, "tab:receiver": t_receiver, "tab:rates": t_rates},
            "supplement.tex": {"tab:S2": t_s2, "tab:S4": t_s4, "tab:S5": t_s5, "tab:S6": t_s6, "tab:S7": t_s7, "tab:S8": t_s8,
                               "tab:graph_v4": t_graph_v4}}


def isle(tex, label, satirlar):
    """Tablodaki satirlarin hucrelerini degistirir -> (yeni metin, [(satir basi, eski, yeni)])."""
    i = tex.index(f"\\label{{{label}}}")
    j = tex.index("\\end{tabular}", i)
    L, fark, kullanilan = tex[i:j].split("\n"), [], set()
    bas_i = next(n for n, x in enumerate(L) if "\\midrule" in x)
    for bas, yeni in satirlar:
        # satir basi: hucre sonu sayilsin diye tek bosluk "bosluk ya da &" demektir
        ara = re.compile(re.escape(bas.strip()).replace(r"\ \&\ ", r"\s*&\s*") + (r"(?=\s|&)" if bas.endswith(" ") else ""))
        hit = [n for n in range(bas_i, len(L)) if n not in kullanilan and ara.match(L[n].strip())]
        if bas.endswith("  "):                                       # iki bosluk: hucrenin tamami
            hit = [n for n in hit if L[n].split("&")[0].strip() == bas.strip()]
        if len(hit) != 1:
            raise ValueError(f"{label}: {bas!r} icin {len(hit)} satir")
        n = hit[0]
        kullanilan.add(n)
        govde, son = L[n].rsplit("\\\\", 1)
        h = govde.split("&")
        if len(h) != len(yeni) + 1:
            raise ValueError(f"{label}: {bas!r} {len(h) - 1} hucre, {len(yeni)} bekleniyor")
        for c, y in enumerate(yeni, 1):
            if y is not None and h[c].strip() != y:
                fark.append((f"{bas.strip()} [{c}]", h[c].strip(), y))
                h[c] = f" {y} "
        L[n] = "&".join(h).rstrip() + " \\\\" + son
    return tex[:i] + "\n".join(L) + tex[j:], fark


def cumle(k):
    """Duz metinde gecen sayilarin yeni degerleri (kaynagi olan her blok ayri)."""
    def sig():
        for v in ("v3", "v4", "sevmix"):
            f = k.o / v / "anlamlilik" / "anlamlilik.csv"
            if f.exists():
                print(f"\n-- {v}: eslesmis farklar\n" + pd.read_csv(f)[["A", "B", "mean_dF1", "boot_lo", "boot_hi", "seeds_A_better", "p_corr_t"]].round(4).to_string(index=False))

    def varsayilan():
        z = k.ozet()
        print("\n-- varsayilan ayar: LP tam - LightGBM, oracle - ana, base (akla yatkinlik ozellikleri yok)")
        print(z.loc[["E5"], ["F1", "dLGBM_dF1", "dLGBM_p", "dLPtam_dF1", "dLPtam_p"]].round(4).to_string())
        print(z.loc[["oracle", "base"], ["F1", "d_ana_dF1", "d_ana_p"]].round(4).to_string())
        lp = {s: pd.read_csv(next((k.o / "varsayilan" / f"lp_full_s{s}").glob("table3_local_preserving*.csv"))).F1[0] for s in SEEDS}
        for m in ("evolvegcn_hi", "evolvegcn_o", "tgn"):
            d = np.array([lp[s] - x for s, x in k.gnn(m).items()])
            print(f"LP tam - {m}: {d.mean():+.3f}, p={corrected_t(d, 352, 77)[1]:.3g}")

    def base_replay():
        v = [pd.read_csv(k.o / "varsayilan" / f"base_deploy_s{s}" / "table3.csv").set_index("Model").F1_replay for s in SEEDS]
        print("\n-- akla yatkinlik ozellikleri olmadan replay F1\n" + pd.concat(v, axis=1).mean(axis=1).round(3).to_string())

    def v4():
        print("\n-- v4: genel ve saldiri basina F1")
        print({f: ort(k.f1("v4", f)) for f in ("lp", "lgbm", "xgb", "lgbm_nbr", "xgb_nbr")})
        print(k.k4("v4").F1.unstack(0).round(3).to_string())

    def katman():
        for v in ("v3", "f1", "f2", "cps", "f1_cps"):
            t = k.k4(v)
            print(f"\n-- katman {v}: F1; son satir FPR\n" + pd.concat([t.F1.unstack(0).dropna(), t.FPR.unstack(0).loc[["benign_only"]]]).round(3).to_string())

    def kural():
        print("\n-- kurallar\n" + k.csv("kural", "rule_baseline_ozet.csv", index_col=0).round(3).to_string())

    def e8():
        print("\n-- genelleme, butun ayarlar\n" + k.csv("e8", "e8_ozet.csv").set_index("ayar")[["LP-GNN", "LightGBM", "XGBoost", "LightGBM+komsu", "XGBoost+komsu"]].round(3).to_string())

    def rx():
        print("\n-- kayipli alici\n" + k.csv("rx", "rx_karsilastirma.csv").drop(columns="tohum_GA").round(3).to_string(index=False))

    def siddet():
        print("\n-- karisik siddet ayari\n" + k.csv("sevmix", "siddet.csv").to_string(index=False))

    def kapilar():
        for v in ("v3", "v4"):
            t = k.csv(f"leak_audit_{v}.csv")
            print(f"\n-- tek alan kapisi {v}: {len(t)} satir, {len(t.columns)} sutun\n" + t.describe().loc[["max"]].T.to_string())

    def uper():
        u = (k.o / "logs" / "uper.log").read_text()
        bl = re.findall(r"== (\S+) \S+\nkayit: (\d+).*\n.*: (\d+)/(\d+) .*\nUPER boyutu \(bayt\): ort ([\d.]+)", u)
        t = pd.DataFrame(bl, columns=["veri", "n", "es", "kod", "bayt"]).astype({"n": int, "es": int, "kod": int, "bayt": float})
        print("\n-- UPER gidis-donus")
        for v, x in t.groupby("veri"):
            print(f"{v}: {len(x)} senaryo, {x.n.sum()} kayit, birebir {x.es.sum()}, ort {np.average(x.bayt, weights=x.n):.1f} bayt, senaryo ort {x.bayt.min()}-{x.bayt.max()}")

    def graf():
        for ad in ("graf_kontrol", "g2"):
            f = k.o / "graf_saldiri" / f"{ad}_fark.csv"
            t = pd.read_csv(f)
            print(f"\n-- graf kollari {ad}\n" + t[t.attack.isin(["ALL", ATT["T3"], ATT["T5"]])][["A", "B", "attack", "dF1", "boot_lo", "boot_hi", "A_better", "p"]].round(4).to_string(index=False))

    def derece():
        for v in ("v3", "v4"):
            s = json.loads((k.o / "graf_denetimi" / v / "ozet.json").read_text())
            print(f"\n-- graf dereceleri {v}: bos komsuluk {s['bos_komsuluk_dep']:.3f}, nesne/mesaj {s['nesne_per_mesaj']:.2f}, CP nesne orani {s['nesnelerin_CP_istasyonu_orani_oracle']:.3f}")
            print(k.csv("graf_denetimi", v, "saldiri_tipi_derece.csv").to_string(index=False))
        print("\n-- eslestirme\n" + (k.o / "logs" / "eslesme.log").read_text())

    for f in (sig, varsayilan, base_replay, v4, katman, kural, e8, rx, siddet, kapilar, uper, graf, derece):
        try:
            f()
        except (FileNotFoundError, KeyError) as e:
            print(f"\n-- {f.__name__}: EKSIK ({e})")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sonuc", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--scenarios", type=Path, required=True)
    p.add_argument("--gnn", type=Path, nargs="*", default=[])
    p.add_argument("--tex", type=Path, required=True, help="cpmbench_ppr dizini")
    p.add_argument("--yaz", action="store_true")
    p.add_argument("--cumle", action="store_true")
    a = p.parse_args(argv)
    k, atla = Kaynak(a), []
    for dosya, tb in TABLOLAR.items():
        tex = (a.tex / dosya).read_text()
        for label, fn in tb.items():
            try:
                satir = list(fn(k))
            except FileNotFoundError as e:
                atla.append(f"{label}: {e}")
                continue
            tex, fark = isle(tex, label, satir)
            print(f"{label}: {len(satir)} satir, {len(fark)} hucre degisti")
            for s, e, y in fark:
                print(f"    {s}: {e} -> {y}")
        if a.yaz:
            (a.tex / dosya).write_text(tex)
    for x in atla:
        print("ATLANDI", x)
    if a.cumle:
        cumle(k)
    return atla


if __name__ == "__main__":
    main()
