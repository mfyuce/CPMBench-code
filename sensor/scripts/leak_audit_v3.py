"""
Sizinti denetimi (E2 kabul olcutu): v3 YAYIMLANAN kayitlarin ham alanlarinin her biri tek basina (tek esik)
bir saldiriyi benign'den ne kadar ayiriyor? Mesaj duzeyi AUC (max(AUC, 1-AUC)). Etiket yalniz .ann.jsonl'den.
Yuksek AUC iki sey olabilir: (a) uretim izi (kabul edilemez), (b) saldirinin kendisinin dogal etkisi
(or. hayalet nesne -> nesne sayisi artar). Rapor yorumlanmali.

  python scripts/leak_audit_v3.py --v3 D/v3 --n 120 --out results_r1/leak_audit_v3.csv

Sensor verisi (kayitta `sensorIDs` varsa; yalniz cekirdek istasyonlar) uc grup alan daha ekler:
- donanim ve liste: ilan edilen sensorler, donanim turu, nesne basina sensor sayisi, tur basina pay, kendi sensorunun gorus alani disi;
- zaman davranisi (ayni istasyon + objectID'nin onceki mesaji, dunya cercevesi): hizin degisimi, ardisik degisimlerin yonu (suzgec gecikmesi
  gercek ivmede ayni yone iter), konum-hiz tutarliligi, son 3 s hiz araligi, liste degisimi;
- `--sensor-root D --arm MIX --cell n38 --assignment kosul_s42.csv`: karisik egitim verisi; her senaryo atandigi kosuldan okunur, kosul da alandir.
Nesne duzeyi (`level=object`): uydurulan ya da degistirilen nesne ile ayni turden saldirgan OLMAYAN mesajlarin nesneleri. `const_*` satirlari
durust tarafi da hemen hemen sabit hizli izlerle sinirlar: uydurma iz sabit hizli oldugu icin ayrisma varsa kalan fark uretim izidir.
`--v2x D/v2x`: CAM-CPM ve BSM-CPM farki, CAM araligi, CAM'siz sure, ilk mesaj (S1f bolum 5; v2x_messages.CamCheck).
`--gate 0.60`: esigi asan ve `--explained` (attack,level,field,reason) dosyasinda aciklanmayan alan varsa cikis kodu 2 (S1 4.2).
`--null K` (yalniz tani, cikis kodunu DEGISTIRMEZ): esigi asan mesaj duzeyi satirlar icin sahte saldirgan sifir dagilimi. Her saldiri sahnesinde
gercek saldirgan yerine ayni sahnenin rastgele bir durust istasyonu "saldirgan" sayilir (satir sayisi saldirganinkine yeniden orneklenir),
ayni alanin AUC'si K kez hesaplanir (durust havuz sabit); ayrica nesne sayisina katmanli gozlenen AUC (auc_nobj).
Gozlenen AUC bu dagilimin icindeyse ayrisma az sahneden (sahne/arac secimi sansi) gelir, saldiri uretiminin izi degildir. Cikti `<out>.null.csv`.
"""
import argparse, math, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from annotations import ann_path, core_stations, hold_sensors, iter_public, scenario_files, scenario_id
from realism_layers import _world_objs
from v2x_messages import CamCheck


def msg_fields(r):
    vd = r["stationDataContainer"]["vehicleData"]
    rp = r["managementContainer"]["referencePosition"]
    ob = r["perceivedObjects"]
    f = {"stationID": r["stationID"], "generationDeltaTime": r["generationDeltaTime"],
         "gdt_eq_mc": float(r["generationDeltaTime"] == r["managementContainer"]["generationDeltaTime"]),
         "mc_station_eq": float(r["stationID"] == r["managementContainer"]["stationID"]),
         "lat": rp["latitude"], "lon": rp["longitude"], "alt": rp["altitude"],
         "numberOfPerceivedObjects": r["numberOfPerceivedObjects"], "n_obj_list": len(ob),
         "n_sensors": len(r.get("sensors", []))}                      # telden giden hali: ETSI akisinda cogu mesajda liste yok (0)
    f.update({f"vd_{k}": v for k, v in vd.items()})
    for k in ("objectID", "xDistance", "yDistance", "zDistance", "xSpeed", "ySpeed", "detectionConfidence"):
        v = [o[k] for o in ob]
        f[f"obj_{k}_min"] = min(v) if v else 0.0
        f[f"obj_{k}_max"] = max(v) if v else 0.0
    f["obj_dist_max"] = max((np.hypot(o["xDistance"], o["yDistance"]) for o in ob), default=0.0)
    f["obj_conf_round3"] = float(all(round(o["detectionConfidence"], 3) == o["detectionConfidence"] for o in ob))
    f["obj_class_unknown"] = sum(o["objectClassification"] == "unknown" for o in ob)
    f["obj_extra_keys"] = sum(len(o) for o in ob) - 8 * len(ob)
    f["rec_keys"] = len(r)
    return f


HW_NAMES = {1: "lidar", 2: "basic", 11: "mid", 12: "full"}                    # ilan edilen sensor sayisi -> donanim (sensor_model.HARDWARE)
KINDS = ("lidar", "camera", "radar")
MAX_GAP, WINDOW = 10, 30                                                     # tik: onceki mesaj en cok 1 s once; hiz araligi penceresi 3 s
CONST_MPS = 1.0                                                              # "sabit hizli" iz: son 3 s'de hiz vektoru bundan az degismis
TRACK_FIELDS = ("accel", "dv_cos", "pos_vel_gap", "v_range", "list_changed", "list_diff")


def kind_of(i):
    return "lidar" if i == 1 else "camera" if i <= 7 else "radar"


class Tracks:
    """Istasyon + objectID basina yayimlanan gecmis. step(r) -> nesne sirasiyla {alan: deger}; gecmisi olmayan alan NaN."""

    def __init__(self):
        self.h = defaultdict(list)                                           # (istasyon, oid) -> [(ts, X, Y, vX, vY, sensorler)]

    def step(self, r):
        W, ts, out = _world_objs(r), r["timestep"], []
        for o in r["perceivedObjects"]:
            h, w, ids = self.h[(r["stationID"], o["objectID"])], W[o["objectID"]], frozenset(o["sensorIDs"])
            d = dict.fromkeys(TRACK_FIELDS, math.nan)
            h[:] = [q for q in h if ts - q[0] <= WINDOW]
            if h and ts - h[-1][0] <= MAX_GAP:
                q = h[-1]
                dt = (ts - q[0]) * 0.1
                dv = (w[2] - q[3], w[3] - q[4])
                d["accel"] = math.hypot(*dv) / dt
                d["pos_vel_gap"] = math.hypot((w[0] - q[1]) / dt - (w[2] + q[3]) / 2, (w[1] - q[2]) / dt - (w[3] + q[4]) / 2)
                d["list_changed"], d["list_diff"] = float(ids != q[5]), float(len(ids ^ q[5]))
                d["v_range"] = max(math.hypot(w[2] - p[3], w[3] - p[4]) for p in h)
                if len(h) > 1:
                    e = (q[3] - h[-2][3], q[4] - h[-2][4])
                    n = math.hypot(*dv) * math.hypot(*e)
                    d["dv_cos"] = (dv[0] * e[0] + dv[1] * e[1]) / n if n > 0 else 0.0
            h.append((ts, *w, ids))
            out.append(d)
        return out


def object_fields(r, tracks):
    """Nesne basina sensor ve zaman alanlari."""
    from sensor_lists import Coverage, mask_of
    cov, out = Coverage(r["sensors"]), []
    for o, t in zip(r["perceivedObjects"], tracks):
        ids = o["sensorIDs"]
        d = {"n_sens": len(ids), "outside_fov": float(bool(mask_of(ids) & ~cov.at(o["xDistance"], o["yDistance"], o["objectClassification"])))}
        d.update({f"has_{k}": float(any(kind_of(i) == k for i in ids)) for k in KINDS})
        d.update(dist=math.hypot(o["xDistance"], o["yDistance"]), z=o["zDistance"], speed=math.hypot(o["xSpeed"], o["ySpeed"]))
        out.append(dict(d, **t))
    return out


def sensor_msg_fields(r, objs):
    """Mesaj duzeyi: ilan edilen donanim + nesne alanlarinin en kucuk, en buyuk ve ortalamasi (nesne/gecmis yoksa NaN)."""
    own = {s["sensorID"] for s in r["sensors"]}
    f = {f"hw_{n}": float(len(own) == k) for k, n in HW_NAMES.items()}
    f.update(sens_range_sum=sum(s["range_m"] for s in r["sensors"]), sens_unused=len(own - {i for o in r["perceivedObjects"] for i in o["sensorIDs"]}))
    f["sens_undeclared"] = sum(i not in own for o in r["perceivedObjects"] for i in o["sensorIDs"])
    f["sens_total"] = sum(d["n_sens"] for d in objs)
    f["sens_single"] = sum(d["n_sens"] == 1 for d in objs)
    for k in objs[0] if objs else ():
        if k in ("dist", "z", "speed"):                                      # msg_fields'ta zaten var
            continue
        v = [d[k] for d in objs if not math.isnan(d[k])]
        if v:
            f.update({f"o_{k}_min": min(v), f"o_{k}_max": max(v), f"o_{k}_mean": sum(v) / len(v)})
    return f


def scenario_rows(pairs, sid, attack, core=None, condition=None, step=5, v2x=None):
    """pairs: (yayimlanan kayit, annotation). Dondurur (mesaj satirlari, nesne satirlari). Gecmis BUTUN mesajlardan, satir `step` tikte bir."""
    msgs, objs, tr = [], [], Tracks()
    pairs = [(r, a) for r, a in pairs if core is None or r["stationID"] in core]
    sensor = any("sensorIDs" in o for r, _ in pairs for o in r["perceivedObjects"])      # R1 kaydinda yok: alanlar degismez
    raw, anns = [r for r, _ in pairs], [a for _, a in pairs]
    for q, r, ann in zip(raw, hold_sensors(raw), anns):                      # q: telden giden hali; r: alicinin son bildigi sensor listesiyle
        t = tr.step(r) if sensor else None
        if r["timestep"] % step:
            continue
        key = {"label": ann["label"], "scen_attack": attack, "scenario": sid}
        d = msg_fields(q)
        if sensor:
            of = object_fields(r, t)
            d.update(sensor_msg_fields(r, of))
            bad = [a["isMalicious"] for a in ann["objects"]]
            if ann["label"] == "benign" or any(bad):                         # saldirgan mesajindaki durust nesne karsilastirmaya girmez
                objs += [dict(f, cls=o["objectClassification"], bad=b, **key)
                         for f, o, b in zip(of, r["perceivedObjects"], bad) if b or ann["label"] == "benign"]
        if v2x is not None:
            d.update(v2x.fields(q))
        if condition is not None:
            d.update({f"cond_{c}": float(condition == c) for c in ("day", "night", "rain", "fog")})
        msgs.append(dict(d, **key))
    return msgs, objs


def _auc(y, x):
    ok = ~np.isnan(x)
    y, x = y[ok], x[ok]
    if len(y) == 0 or y.all() or not y.any():
        return None, int(y.sum())
    if np.std(x) == 0:
        return 0.5, int(y.sum())
    v = roc_auc_score(y, x)
    return max(v, 1 - v), int(y.sum())


META = ("label", "scen_attack", "scenario", "cls", "bad")


def audit(msgs, objs):
    """Uzun tablo: attack, level (message | object), field, auc, n_attack (gecerli saldiri satiri), n_scen (o saldirinin senaryosu)."""
    out, df = [], pd.DataFrame(msgs)
    feats = [c for c in df.columns if c not in META]
    for att in sorted(set(df.label) - {"benign"}):
        sub = df[df.label.isin(["benign", att])]
        y = (sub.label == att).values
        for c in feats:
            auc, n = _auc(y, sub[c].astype(float).values)
            if auc is not None:
                out.append(dict(attack=att, level="message", field=c, auc=auc, n_attack=n, n_scen=sub.scenario[y].nunique()))
    ob = pd.DataFrame(objs)
    if len(ob):
        feats = [c for c in ob.columns if c not in META]
        for att in sorted(set(ob.label[ob.bad])):
            bad = ob[ob.bad & (ob.label == att)]
            good = ob[~ob.bad & ob.cls.isin(set(bad.cls))]
            for pre, g, b in (("", good, bad), ("const_", good[good.v_range < CONST_MPS], bad[bad.v_range < CONST_MPS])):
                sub = pd.concat([g, b])
                for c in feats if not pre else TRACK_FIELDS:
                    auc, n = _auc(sub.bad.values.astype(bool), sub[c].astype(float).values)
                    if auc is not None:
                        out.append(dict(attack=att, level="object", field=pre + c, auc=auc, n_attack=n, n_scen=b.scenario.nunique()))
    t = pd.DataFrame(out)
    t["auc"] = t["auc"].astype(float).round(4)
    return t.sort_values(["attack", "level", "auc"], ascending=[True, True, False])


def _auc_vs(pool_sorted, x):
    """AUC(x > havuz), esitlik yarim; max(AUC, 1-AUC)."""
    x = x[~np.isnan(x)]
    if len(x) == 0 or len(pool_sorted) == 0:
        return math.nan
    lo, hi = np.searchsorted(pool_sorted, x, "left"), np.searchsorted(pool_sorted, x, "right")
    v = float(((lo + hi) / 2).mean() / len(pool_sorted))
    return max(v, 1 - v)


def _strat_auc(df, y, field, by="numberOfPerceivedObjects", cap=10):
    """Nesne sayisina katmanli AUC (saldirgan satir sayisiyla agirlikli); sira istatistigi etkisini ayirir."""
    k = df[by].clip(upper=cap)
    tot, w = 0.0, 0
    for _, idx in df.groupby(k).groups.items():
        yy, xx = y[df.index.get_indexer(idx)], df.loc[idx, field].astype(float).values
        v, n = _auc(yy, xx)
        if v is not None and n:
            tot, w = tot + v * n, w + n
    return round(tot / w, 4) if w else math.nan


def pseudo_null(msgs, rows, k=200, seed=0):
    """rows: mesaj duzeyi (attack, field, auc). Her saldiri sahnesinde gercek saldirgan yerine ayni sahnenin rastgele bir durust istasyonu;
    o istasyonun satirlari saldirganin o sahnedeki satir sayisina yeniden orneklenir (sahne agirligi ayni kalir: sahne sabiti alanlarda
    sifir = gozlenen). Dondurur: null p50/p95, gozlenenden buyuk-esit payi (p_ge) ve nesne sayisina katmanli gozlenen AUC (auc_nobj)."""
    df, g, out = pd.DataFrame(msgs), np.random.default_rng(seed), []
    ben = df[df.label == "benign"]
    for att, grp in rows.groupby("attack"):
        bad = df[df.label == att]
        n_att = bad.groupby("scenario").size()
        cand = {s: list(ben[ben.scenario == s].groupby("stationID").groups.values()) for s in n_att.index}
        cand = {s: c for s, c in cand.items() if len(c)}
        if not cand:
            continue
        sub = df[df.label.isin(["benign", att])]
        y = (sub.label == att).values
        for r in grp.itertuples():
            pool = np.sort(ben[r.field].astype(float).dropna().values)
            col = ben[r.field].astype(float)
            null = []
            for _ in range(k):
                idx = np.concatenate([g.choice(np.asarray(c[g.integers(len(c))]), n_att[s]) for s, c in cand.items()])
                null.append(_auc_vs(pool, col.loc[idx].values))
            null = np.array(null)
            out.append(dict(attack=att, field=r.field, auc=r.auc, n_scen=len(cand), null_p50=round(float(np.nanmedian(null)), 4),
                            null_p95=round(float(np.nanpercentile(null, 95)), 4), p_ge=round(float(np.nanmean(null >= r.auc - 1e-9)), 4),
                            auc_nobj=_strat_auc(sub, y, r.field) if "numberOfPerceivedObjects" in sub else math.nan))
    return pd.DataFrame(out)


def sources(a):
    """[(dosya, manifesto satiri, kosul ya da None)]."""
    if a.v3:
        out = []
        for d in a.v3:
            man, files = pd.read_csv(d / "manifest.csv").set_index("scenario_id"), scenario_files(d)
            pick = np.random.default_rng(0).choice(files, size=min(a.n, len(files)), replace=False)
            out += [(f, man.loc[scenario_id(f)], None) for f in pick]
        return out
    asg, out = pd.read_csv(a.assignment), []                               # test satirinda kosul bos (her kosulda ayri): `--v3 .../wire`
    for (cond, split), g in asg.groupby(["condition", "split"]):
        if a.split and split != a.split:
            continue
        d = a.sensor_root / cond / a.arm / a.cell / "wire"
        man, here = pd.read_csv(d / "manifest.csv").set_index("scenario_id"), {scenario_id(f): f for f in scenario_files(d)}
        miss = [s for s in g.scenario_id if s not in here]
        if miss:
            sys.exit(f"{d}: atanan {len(miss)} senaryo yok, {miss[:3]}")
        out += [(here[s], man.loc[s], cond) for s in g.scenario_id]
    return sorted(out, key=lambda x: scenario_id(x[0]))[: a.n]


def violations(t, gate, explained=None):
    """Esigi asan, aciklanmamis satirlar. explained'de field `*` butun alanlari kapsar."""
    v = t[t.auc > gate]
    if explained is None:
        return v
    if not {"attack", "level", "field", "reason"} <= set(explained.columns):
        raise ValueError(f"aciklama dosyasi attack,level,field,reason ister, gelen {list(explained.columns)} "
                         "(docs/wide_explained.csv wide_probe.py icindir, grup duzeyi)")
    if explained.reason.isna().any() or (explained.reason.astype(str).str.strip() == "").any():
        raise ValueError("aciklama dosyasinda gerekcesiz satir var")
    ex = set(zip(explained.attack, explained.level, explained.field))
    return v[[not ({(r.attack, r.level, r.field), (r.attack, r.level, "*")} & ex) for r in v.itertuples()]]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--v3", type=Path, nargs="+", help="veri dizini (R1 ya da sensor `wire`); birden cok dizin ayni sahnelerin baska saldirganli surumleri")
    g.add_argument("--sensor-root", type=Path, help="sensor_pipeline.py build ciktisi; --assignment ile")
    p.add_argument("--assignment", type=Path, help="sensor_plan.py conditions ciktisi")
    p.add_argument("--arm", default="MIX")
    p.add_argument("--cell", default="n38")
    p.add_argument("--split", choices=("train", "val"))
    p.add_argument("--n", type=int, default=120)
    p.add_argument("--v2x", type=Path, nargs="+", help="sensor_pipeline.py ciktisindaki v2x dizini; tek (ortak) ya da --v3 sirasiyla dizin basina bir")
    p.add_argument("--gate", type=float)
    p.add_argument("--explained", type=Path)
    p.add_argument("--null", type=int, default=0, help="esigi asan mesaj alanlari icin sahte saldirgan sifir dagilimi, K tekrar (yalniz tani)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.sensor_root and not a.assignment:
        p.error("--sensor-root icin --assignment gerekir")
    v2x = a.v2x or []
    if len(v2x) > 1 and len(v2x) != len(a.v3 or []):
        p.error("--v2x: tek dizin ya da --v3 dizini basina bir tane")
    of = dict(zip(a.v3, v2x)) if len(v2x) > 1 else {}
    msgs, objs = [], []
    for f, row, cond in sources(a):
        vd = of.get(f.parent, v2x[0] if v2x else None)
        m, o = scenario_rows(zip(iter_public(f), iter_public(ann_path(f))), scenario_id(f), row["attack_type"], core_stations(f), cond,
                             v2x=CamCheck(vd, scenario_id(f)) if vd else None)
        msgs += m
        objs += o
    t = audit(msgs, objs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out, index=False)
    print(t.groupby(["attack", "level"]).head(5).to_string(index=False))
    if a.gate:
        v = violations(t, a.gate, pd.read_csv(a.explained) if a.explained else None)
        if len(v) and a.null:
            nl = pseudo_null(msgs, v[v.level == "message"], a.null)
            nl.to_csv(a.out.with_suffix(".null.csv"), index=False)
            print("\nSAHTE SALDIRGAN SIFIR DAGILIMI (tani, kapiyi degistirmez):\n" + nl.to_string(index=False))
        if len(v):
            print(f"\nDUR: {len(v)} aciklanmamis alan AUC > {a.gate}\n" + v.to_string(index=False))
            sys.exit(2)


if __name__ == "__main__":
    main()
