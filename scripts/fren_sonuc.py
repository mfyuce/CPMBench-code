"""
R1 deney 2 (docs/R1_fren_uyum.md, on kayitli; tanimlar sonuctan once): fren sonucu, cevrimdisi ve karsi-olgusal. Araclar CPM'e tepki
vermez; olcu "alici CPM'e gore fren karar verseydi ne olurdu" sorusudur.

Kural (sabit): her alici r ve tik t icin son 1 s'de (t-9..t) BASKA istasyonlardan alinan CPM nesneleri dunya cercevesinde (world_frame)
r'nin yon cercevesine alinir. Tehlike: boyuna 0 < x <= 50 m, yanal |y| <= 1,75 m, v_c = v_r - v_obj,boyuna > 0, TTC = x / v_c < 2,0 s.
Fren olayi = tehlikenin yukselen kenari; ayni alicida iki olay arasi en az 1 s (10 tik).
Uc akis, ayni alicilar ve tikler: (i) saldirisiz (temiz akis, temiz_geri.py), (ii) saldirili dedektorsuz (v3_r1), (iii) saldirili +
dedektor (o pencerede isaretlenen gonderenin mesajlari atilir; pencere e8_receiver ile ayni, (t + 9) // 10).
Eslesme: ayni alici, |dt| <= 0,5 s (5 tik). Gereksiz fren: (ii)/(iii)'te olup (i)'de karsiligi olmayan; kacirilan: (i)'de olup
(ii)/(iii)'te karsiligi olmayan; dedektor bedeli: benign_only senaryolarda (iii)'un (i)'e gore kacirdigi.

Uygulama secimleri (tanimi degistirmez, raporda yazilir): alicilar gercek CP araclari (temiz akistaki istasyonlar); alicinin kendi
konumu, yonu ve boyuna hizi dunya gercegindan (truth_v3; alici kendini V2X'ten ogrenmez). Nesneye zaman duzeltmesi yok (kural "son 1 s'de
alinan nesneler"). T4 senaryolarinda saldirganin son 10 tikteki temiz kaydi bilinmez (temiz_geri.py, bilinmeyen.json): penceresi bu
tiklere degen tikler UC akista da disarida.
Tani (kurala girmez, ayri sutun `*_kendisiz`): kural alicinin kendisini bildiren nesneleri ayiklamaz; ayni olculer alicinin kendisi
(groundTruthID = r, yalniz olcum) disarida birakilarak da yazilir. Birincil sonuc on kayitli kuraldir.

  python scripts/fren_sonuc.py --temiz T/temiz_v3 --v3 D/v3_r1 --truth T/truth --bilinmeyen T/bilinmeyen.json \
      --pred R/fren/*/pred_units_*.csv.gz --out R/fren_sonuc.csv --workers 32
  python scripts/fren_sonuc.py --ozet R/fren_sonuc.csv --out R/fren_ozet.csv          # (sonraki adim) saat ve alici basina oranlar
"""
import argparse
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from world_frame import ego_to_world_xy, ego_yaw     # noqa: E402

X_MAX, Y_MAX, TTC_MAX = 50.0, 1.75, 2.0
WIN, REFRACT, MATCH = 10, 10, 5                       # tik (0,1 s): son 1 s, olaylar arasi 1 s, eslesme +-0,5 s
STRIDE = 10                                           # e8_receiver pencere
TICK_S = 0.1


def _jl(p):
    with open(p) as f:
        return [json.loads(x) for x in f if x.strip()]


def objects_table(pubs, anns, drop=None):
    """Mesajlar -> nesne dizileri (ts, gonderen, X, Y, vX, vY, gtid), dunya cercevesinde. drop(ts, st) True ise mesaj atilir."""
    rows = []
    for p, n in zip(pubs, anns):
        ts, st = p["timestep"], p["stationID"]
        if drop is not None and drop(ts, st):
            continue
        rp = p["managementContainer"]["referencePosition"]
        hd = p["stationDataContainer"]["vehicleData"]["heading"]
        yaw = ego_yaw(hd)
        c, s = math.cos(yaw), math.sin(yaw)
        for o, a in zip(p["perceivedObjects"], n["objects"]):
            X, Y = ego_to_world_xy(rp["latitude"], rp["longitude"], hd, o["xDistance"], o["yDistance"])
            g = a.get("groundTruthID")
            rows.append((ts, st, X, Y, o["xSpeed"] * c - o["ySpeed"] * s, o["xSpeed"] * s + o["ySpeed"] * c,
                         -1 if g is None else int(g)))
    a = np.array(rows, dtype=float).reshape(-1, 7)
    return a[np.argsort(a[:, 0], kind="stable")]


def hazards(obj, rx):
    """obj: objects_table; rx: {r: {t: (e, n, yaw_rad, v_long)}} -> ({r: {t: tehlike}}, ayni, alicinin kendisi haric (tani))."""
    ts = obj[:, 0]
    out, out2 = {}, {}
    for r, st in rx.items():
        h, h2 = {}, {}
        for t, (e, n, yaw, v) in st.items():
            lo, hi = np.searchsorted(ts, t - WIN + 1, "left"), np.searchsorted(ts, t, "right")
            o = obj[lo:hi]
            o = o[o[:, 1] != r]
            if len(o) == 0:
                h[t] = h2[t] = False
                continue
            c, s = math.cos(yaw), math.sin(yaw)
            dx, dy = o[:, 2] - e, o[:, 3] - n
            x, y = dx * c + dy * s, -dx * s + dy * c
            vc = v - (o[:, 4] * c + o[:, 5] * s)
            with np.errstate(divide="ignore", invalid="ignore"):
                m = (x > 0) & (x <= X_MAX) & (np.abs(y) <= Y_MAX) & (vc > 0) & (x / vc < TTC_MAX)
            h[t] = bool(m.any())
            h2[t] = bool((m & (o[:, 6] != r)).any())
        out[r], out2[r] = h, h2
    return out, out2


def events(hz):
    """{r: {t: tehlike}} -> {r: [t]}: yukselen kenar, ayni alicida olaylar arasi >= REFRACT tik."""
    out = {}
    for r, h in hz.items():
        ev, last, prev = [], -10**9, False
        for t in sorted(h):
            cur = h[t]
            if cur and not prev and t - last >= REFRACT:
                ev.append(t)
                last = t
            prev = cur
        out[r] = ev
    return out


def unmatched(a, b):
    """a'daki olaylardan b'de ayni alicida |dt| <= MATCH karsiligi olmayanlarin sayisi."""
    n = 0
    for r, ev in a.items():
        tb = np.array(b.get(r, []), dtype=float)
        for t in ev:
            n += not (len(tb) and np.min(np.abs(tb - t)) <= MATCH)
    return n


def _ev(obj, rx):
    h, h2 = hazards(obj, rx)
    return events(h), events(h2)


def receivers(truth, clean_pubs, excl):
    """{r: {t: (e, n, yaw, v_long)}}: temiz akistaki (r, t) kayitlari, durumu dunya gercegindan; excl tikler disarida."""
    T = {t["timestep"]: {a["id"]: a for a in t["actors"]} for t in truth}
    rx = {}
    for p in clean_pubs:
        t, r = p["timestep"], p["stationID"]
        if t in excl.get(r, set()) or t in excl.get(None, set()):
            continue
        a = T[t][r]
        yaw = math.radians(a["yaw"])
        rx.setdefault(r, {})[t] = (a["x"], a["y"], yaw, a["vx"] * math.cos(yaw) + a["vy"] * math.sin(yaw))
    return rx


def excluded_ticks(unknown):
    """Bilinmeyen temiz kayitlar (t', a) -> penceresi (t-9..t) bunlara degen butun tikler (butun alicilar)."""
    bad = set()
    for t, _ in unknown:
        bad.update(range(t, t + WIN))
    return {None: bad}


def scenario_counts(temiz, v3, truth_dir, unknown, sid, preds):
    """Bir senaryo: preds = [(etiket, {(st, w): y_pred})] -> satirlar."""
    cp, ca = _jl(temiz / f"{sid}.jsonl"), _jl(temiz / f"{sid}.ann.jsonl")
    vp, va = _jl(v3 / f"{sid}.jsonl"), _jl(v3 / f"{sid}.ann.jsonl")
    rx = receivers(_jl(truth_dir / f"{sid}.truth.jsonl"), cp, excluded_ticks(unknown.get(sid, [])))
    E1, E2 = _ev(objects_table(cp, ca), rx), _ev(objects_table(vp, va), rx)
    n = lambda e: sum(map(len, e.values()))
    base = dict(scenario_id=sid, rx_ticks=sum(len(v) for v in rx.values()), n_rx=len(rx))
    for i, suf in enumerate(("", "_kendisiz")):
        e1, e2 = E1[i], E2[i]
        base.update({f"n_i{suf}": n(e1), f"n_ii{suf}": n(e2), f"gereksiz_ii{suf}": unmatched(e2, e1), f"kacan_ii{suf}": unmatched(e1, e2)})
    rows = []
    for tag, flag in preds:
        drop = lambda t, s: flag.get((s, (t + STRIDE - 1) // STRIDE), 0) == 1
        E3 = _ev(objects_table(vp, va, drop=drop), rx)
        row = dict(base, etiket=tag, atilan_mesaj=sum(drop(p["timestep"], p["stationID"]) for p in vp))
        for i, suf in enumerate(("", "_kendisiz")):
            e1, e3 = E1[i], E3[i]
            row.update({f"n_iii{suf}": n(e3), f"gereksiz_iii{suf}": unmatched(e3, e1), f"kacan_iii{suf}": unmatched(e1, e3)})
        rows.append(row)
    return rows


def _job(a):
    return scenario_counts(*a)


def ozet(df):
    """Senaryo satirlari -> (etiket, saldiri) basina alici-saat basina oranlar; sonra model ve saldiri basina bolmeler ort +- sd.
    etiket = '<kosu>/<model>' (kosu adi tohumu tasir)."""
    df = df.copy()
    df["model"] = df["etiket"].str.split("/").str[-1]
    cols = [c + suf for suf in ("", "_kendisiz") for c in ("n_i", "n_ii", "n_iii", "gereksiz_ii", "gereksiz_iii", "kacan_ii", "kacan_iii")]
    g = df.groupby(["model", "etiket", "attack_type"])[cols + ["rx_ticks"]].sum().reset_index()
    h = g["rx_ticks"] * TICK_S / 3600.0
    for c in cols:
        g[c + "_per_rxh"] = g[c] / h
    rate = [c + "_per_rxh" for c in cols]
    return g.groupby(["model", "attack_type"])[rate].agg(["mean", "std"]).reset_index()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--temiz", type=Path); p.add_argument("--v3", type=Path); p.add_argument("--truth", type=Path)
    p.add_argument("--bilinmeyen", type=Path); p.add_argument("--pred", type=Path, nargs="*", default=[])
    p.add_argument("--out", type=Path, required=True); p.add_argument("--workers", type=int, default=8)
    p.add_argument("--ozet", type=Path, default=None, help="fren_sonuc.csv -> ozet tablo")
    a = p.parse_args(argv)
    if a.ozet:
        t = ozet(pd.read_csv(a.ozet))
        t.to_csv(a.out, index=False)
        print(t.round(3).to_string(index=False))
        return
    man = pd.read_csv(a.v3 / "manifest.csv").set_index("scenario_id")
    unknown = {s: [tuple(x) for x in v] for s, v in json.loads(a.bilinmeyen.read_text()).items()} if a.bilinmeyen else {}
    by_sid = {}
    for f in a.pred:
        d = pd.read_csv(f)
        tag = f"{f.parent.name}/{f.name[len('pred_units_'):-len('.csv.gz')]}"
        for sid, g in d.groupby("scenario_id"):
            by_sid.setdefault(sid, []).append(
                (tag, {(int(s), int(w)): int(y) for s, w, y in g[["station_id", "window", "y_pred"]].itertuples(index=False)}))
    jobs = [(a.temiz, a.v3, a.truth, unknown, sid, pr) for sid, pr in sorted(by_sid.items())]
    with Pool(a.workers) as pool:
        rows = [r for rs in pool.imap(_job, jobs, chunksize=1) for r in rs]
    out = pd.DataFrame(rows)
    out.insert(1, "attack_type", out["scenario_id"].map(man["attack_type"]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    # durma olcutu yan kontrolu: benign_only senaryoda (ii) = (i) olmali (ayni mesajlar)
    b = out[out["attack_type"] == "benign_only"]
    print(f"{len(by_sid)} senaryo, {len(out)} satir -> {a.out}; benign_only (ii) != (i) olay farki: "
          f"{int((b['gereksiz_ii'] + b['kacan_ii']).sum())}")


if __name__ == "__main__":
    main()
