"""
Salt okur: yayimlanan veri ile CARLA dunya gercegi (truth/) ayni kosudan mi? Alici gorunumu (rx_graph) truth'u baska dizinden alacaksa once bu.
Durust kayitta (etiket benign, gonderen = gercek gonderen) hiz ve yon gurultusuzdur (cpm_encoder: round 2 ve 1 hane), konum +N(0, 0,5 m):
hiz ve yon yuvarlama payi icinde birebir, konum artigi eksen basina std ~0,5 olmali. Butun kayitlarda (saldiri dahil) verici o tikte truth'ta olmali.
Ayirt etme gucu: ayni olcum 1 tik kaydirilmis truth ile de basilir (belirgin bozulmali). Uyumsuzlukta cikis kodu 1. Depoya bagimli degil.

  python truth_denetim.py <veri/v3_r1> <e1_v3/truth> [isci]
"""
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

R, LAT0, LON0 = 6378137.0, 48.8566, 2.3522      # cpm_encoder.carla_to_wgs84


def jl(p):
    with open(p) as f:
        return [json.loads(x) for x in f if x.strip()]


def job(a):
    f, tdir = a
    sid = f.name[:-len(".jsonl")]
    tf = tdir / f"{sid}.truth.jsonl"
    if not tf.exists():
        return sid, None
    T = {t["timestep"]: {x["id"]: x for x in t["actors"]} for t in jl(tf)}
    pub, ann = jl(f), jl(f.with_name(sid + ".ann.jsonl"))
    assert len(pub) == len(ann), sid
    o = dict(kayit=len(pub), eksik=0, cp_degil=0, durust=0, hiz=0, yon=0, n1=0, hiz1=0, yon1=0, s2=0.0, maxd=0.0,
             tik_fark=len({r["timestep"] for r in pub} ^ set(T)))
    for r, n in zip(pub, ann):
        ts, tx = r["timestep"], n.get("trueStationID", n["stationID"])
        x = T.get(ts, {}).get(tx)
        if x is None:
            o["eksik"] += 1
            continue
        o["cp_degil"] += not x["cp"]
        if n["label"] != "benign" or tx != r["stationID"]:
            continue
        v = r["stationDataContainer"]["vehicleData"]
        bad = lambda y: (abs(v["speed"] - math.hypot(y["vx"], y["vy"])) > 0.0071,
                         abs((v["heading"] - (90 - y["yaw"]) + 180) % 360 - 180) > 0.0551)
        h, g = bad(x)
        o["durust"] += 1; o["hiz"] += h; o["yon"] += g
        p = r["managementContainer"]["referencePosition"]
        dx = math.radians(p["longitude"] - LON0) * R * math.cos(math.radians(LAT0)) - x["x"]
        dy = math.radians(p["latitude"] - LAT0) * R - x["y"]
        o["s2"] += dx * dx + dy * dy; o["maxd"] = max(o["maxd"], math.hypot(dx, dy))
        y = T.get(ts + 1, {}).get(tx)
        if y is not None and math.hypot(x["vx"], x["vy"]) > 1:          # duran arac kaymayi gostermez
            h, g = bad(y)
            o["n1"] += 1; o["hiz1"] += h; o["yon1"] += g
    return sid, o


def main():
    d, t = Path(sys.argv[1]), Path(sys.argv[2])
    files = sorted(p for p in d.glob("*.jsonl") if not p.name.endswith(".ann.jsonl"))
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 16) as pool:
        res = pool.map(job, [(f, t) for f in files], chunksize=1)
    yok = [s for s, o in res if o is None]
    ok = [(s, o) for s, o in res if o]
    if not ok:
        sys.exit("SONUC: UYUMSUZ (truth dosyasi yok)")
    S = {k: sum(o[k] for _, o in ok) for k in ok[0][1]}
    std = math.sqrt(S["s2"] / (2 * max(S["durust"], 1)))
    kotu = [s for s, o in ok if o["eksik"] or o["cp_degil"] or o["tik_fark"] or o["hiz"] or o["yon"]
            or not 0.45 < math.sqrt(o["s2"] / (2 * max(o["durust"], 1))) < 0.55]
    print(f"senaryo {len(files)}, truth dosyasi yok {len(yok)} {yok[:5]}")
    print(f"kayit {S['kayit']:,}; verici o tikte truth'ta yok {S['eksik']}; verici CP degil {S['cp_degil']}; tik kumesi farki {S['tik_fark']}")
    print(f"durust kayit {S['durust']:,}; hiz uyumsuz {S['hiz']}; yon uyumsuz {S['yon']}; konum artigi std {std:.3f} m (beklenen 0,5), "
          f"en buyuk {max(o['maxd'] for _, o in ok):.2f} m")
    print(f"kontrol, truth 1 tik kaydirilmis (hareketli {S['n1']:,}): hiz uyumsuz %{100*S['hiz1']/max(S['n1'],1):.1f}, yon uyumsuz %{100*S['yon1']/max(S['n1'],1):.1f}")
    print(f"uyumsuz senaryo {len(kotu)} {kotu[:8]}")
    iyi = files and not yok and not kotu
    print("SONUC: " + ("UYUMLU" if iyi else "UYUMSUZ"))
    sys.exit(0 if iyi else 1)


if __name__ == "__main__":
    main()
