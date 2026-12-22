"""
H2-9 capraz veri: [5] (Yuce 2025, Mendeley, son surum; BurST-ADMA'dan SUMO ile turetilmis) -> CPMBench
kayit + annotation bicimi. Kararlar sonuca bakmadan verildi (docs/ref5_capraz.md):
  - Kaynak 1 Hz (timestep 0..999 s). tick = 10 * t, generationDeltaTime = (1000 t) mod 65536, pencere 1 s = 1 mesaj.
  - Sozde senaryo: 90 s'lik dilimler (0-89, 90-179, ...); son eksik dilim (990-999) atilir. Her zaman dilimi 300 m'lik kare
    hucrelere bolunur (gonderen dilimdeki ilk konumuna gore; 300 m metindeki iletisim menzili). Kimlik r5_<dilim>_<hucre>.
    Neden: tek dilimde 300'e kadar gonderen var, gonderen ciftleri arasi eslestirme kare ile buyuyor (ilk deneme prep'te
    dosya basina 10 s -> 392 s); mekan dilimi CPMBench sahnelerinin yerel boyutuna yaklastirir. Tek gonderenli hucre atilir.
  - Gonderen durumu `is_self == 1` satirindan; x/y kaynakta boylam/enlem DERECESI:
    yerel dogu/kuzey metreye -> world_frame.en_to_latlon; heading SUMO
    derecesi (kuzeyden saat yonu) = ETSI heading. Boyut kaynakta yok: tip basina sabit (TYPE_DIM).
  - Nesneler ayni cpm_id'nin algilama satirlari; her nesne uc sensorde tekrarlaniyor, LiDAR > Radar > Camera sirasiyla biri kalir.
    Konum ve hiz (speed_detected, heading_detected) gonderen cercevesine dondurulur (cpm_encoder ile ayni tanim).
    objectID gonderene yerel, (gonderen, nesne) ciftinden sabit 0..65535.
  - Etiket: gonderen satirinin label_detected degeri (BurST-ADMA tipi). 0 benign; 2, 3 (konum ofseti) -> position_falsification;
    7 -> sybil; 1, 4, 5, 6 -> ref5_t1/t4/t5/t6. Nesneler uydurma degil: isMalicious hep False.
  python scripts/ref5_convert.py --csv R/burst_adma_with_cpm_multi_sensors999_cls_all.csv --out N/ref5 [--workers 16]
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from world_frame import en_to_latlon, ego_yaw  # noqa: E402

CHUNK_S = 90
R_EARTH = 6378137.0
TILE_M = 300.0   # mekan dilimi kenari (m): metindeki 300 m iletisim menzili; alici daha uzaktaki gondereni zaten duymaz
MIN_ST = 2       # tek gonderenli dilim atilir (akran yok)
LABEL = {0: "benign", 2: "position_falsification", 3: "position_falsification", 7: "sybil",
         1: "ref5_t1", 4: "ref5_t4", 5: "ref5_t5", 6: "ref5_t6"}
TYPE_DIM = {"car": (4.6, 1.9, 1.5), "bus": (12.0, 2.5, 3.2), "truck": (9.0, 2.5, 3.5), "motorcycle": (2.2, 0.8, 1.4),
            "bicycle": (1.8, 0.6, 1.7), "pedestrian": (0.5, 0.5, 1.8)}
VEHICLE = {"car", "bus", "truck", "motorcycle", "vehicle", "passenger", "emergency", "taxi", "van", "trailer"}
SENSOR_PRI = {"LiDAR": 0, "Radar": 1, "Camera": 2}
SENSORS = [{"sensorID": 1, "sensorType": "lidar", "range_m": 50.0}, {"sensorID": 2, "sensorType": "camera", "range_m": 40.0},
           {"sensorID": 3, "sensorType": "radar", "range_m": 80.0}]
COLS = ["timestep", "cpm_id", "vehicle_id", "detected_vehicle_id", "object_type", "detected_object_type", "label_detected",
        "x_detected", "y_detected", "speed_detected", "heading_detected", "acceleration_detected", "is_self", "sensor_type",
        "detection_confidence"]


def local_id(sender, obj):
    return int.from_bytes(hashlib.sha256(f"{sender}|{obj}".encode()).digest()[:2], "big")


def dims(t):
    return TYPE_DIM.get(str(t).lower(), TYPE_DIM["car"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-st", type=int, default=MIN_ST, help="hucrede en az gonderen (1 = hicbir sey atilmaz; secim yanliligi kontrolu)")
    ap.add_argument("--prefix", default="r5")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.csv, usecols=COLS, dtype={"vehicle_id": str, "detected_vehicle_id": str})
    df = df[df.timestep < (int(df.timestep.max() + 1) // CHUNK_S) * CHUNK_S]
    df["t"] = df.timestep.round().astype(int)
    # x_detected / y_detected kaynakta BOYLAM / ENLEM derecesi (Melbourne, ~145,1 / -37,9), metre degil: gonderen konumlarinin
    # medyanina gore yerel dogu/kuzey metreye cevrilir (esdikdortgen, kucuk alan), sonra world_frame.en_to_latlon ile bizim cerceveye
    lon0, lat0 = float(df.loc[df.is_self == 1, "x_detected"].median()), float(df.loc[df.is_self == 1, "y_detected"].median())
    kx, ky = math.radians(1.0) * R_EARTH * math.cos(math.radians(lat0)), math.radians(1.0) * R_EARTH
    df["x_detected"], df["y_detected"] = (df.x_detected - lon0) * kx, (df.y_detected - lat0) * ky
    self_ = df[df.is_self == 1].drop_duplicates("cpm_id").set_index("cpm_id")
    det = df[df.is_self == 0].copy()
    det["pri"] = det.sensor_type.map(SENSOR_PRI).fillna(9)
    det = det.sort_values(["cpm_id", "detected_vehicle_id", "pri"]).drop_duplicates(["cpm_id", "detected_vehicle_id"])
    st_id = {v: 1000 + i for i, v in enumerate(sorted(df.vehicle_id.unique()))}
    lab_change = self_.groupby("vehicle_id").label_detected.nunique()
    stats = Counter()
    groups = dict(tuple(det.groupby("cpm_id")))
    man = []
    dropped = Counter()
    tiles = []
    for c in range(int(df.t.max()) // CHUNK_S + 1):
        sub_c = self_[(self_.t >= c * CHUNK_S) & (self_.t < (c + 1) * CHUNK_S)]
        if sub_c.empty:
            continue
        # mekan dilimi: gonderen, dilimdeki ilk konumunun TILE_M karesine atanir (tum dilim boyunca orada kalir)
        first = sub_c.sort_values("t").drop_duplicates("vehicle_id")
        cell = {v: (int(math.floor(x / TILE_M)), int(math.floor(y / TILE_M)))
                for v, x, y in zip(first.vehicle_id, first.x_detected, first.y_detected)}
        cells = sorted(set(cell.values()))
        for k, ce in enumerate(cells):
            vs = {v for v, cc in cell.items() if cc == ce}
            part = sub_c[sub_c.vehicle_id.isin(vs)]
            if len(vs) < a.min_st:
                dropped["gonderen"] += len(vs); dropped["mesaj"] += len(part)
                continue
            tiles.append((f"{a.prefix}_{c:02d}_{k:03d}", c, part.sort_values(["t", "vehicle_id"])))
    for sid, c, sub in tiles:
        labs = Counter()
        with open(a.out / f"{sid}.jsonl", "w") as fp, open(a.out / f"{sid}.ann.jsonl", "w") as fa:
            for cpm_id, s in sub.iterrows():
                lat, lon = en_to_latlon(float(s.x_detected), float(s.y_detected))
                h = float(s.heading_detected) % 360.0
                yaw = ego_yaw(h)
                cy, sy = math.cos(yaw), math.sin(yaw)
                L, W, H = dims(s.object_type)
                tick = 10 * (int(s.t) - c * CHUNK_S)
                objs, aobjs = [], []
                g = groups.get(cpm_id)
                if g is not None:
                    for _, o in g.iterrows():
                        dE, dN = float(o.x_detected) - float(s.x_detected), float(o.y_detected) - float(s.y_detected)
                        hv = math.radians(float(o.heading_detected) % 360.0)
                        vE, vN = float(o.speed_detected) * math.sin(hv), float(o.speed_detected) * math.cos(hv)
                        oid = local_id(s.vehicle_id, o.detected_vehicle_id)
                        objs.append({"objectID": oid, "xDistance": round(dE * cy + dN * sy, 2), "yDistance": round(-dE * sy + dN * cy, 2),
                                     "zDistance": 0.0, "xSpeed": round(vE * cy + vN * sy, 2), "ySpeed": round(-vE * sy + vN * cy, 2),
                                     "objectClassification": "vehicle" if str(o.detected_object_type).lower() in VEHICLE else "unknown",
                                     "detectionConfidence": round(float(o.detection_confidence), 3)})
                        aobjs.append({"objectID": oid, "groundTruthID": st_id.get(o.detected_vehicle_id), "isMalicious": False,
                                      "attackType": None})
                st = st_id[s.vehicle_id]
                gdt = (1000 * int(s.t)) % 65536
                rec = {"protocolVersion": 2, "messageID": 14, "stationID": st, "generationDeltaTime": gdt,
                       "managementContainer": {"stationID": st, "referencePosition": {"latitude": lat, "longitude": lon, "altitude": 0.0},
                                               "generationDeltaTime": gdt},
                       "stationDataContainer": {"vehicleData": {"speed": round(float(s.speed_detected), 2), "heading": round(h, 1),
                                                                "acceleration": round(float(s.acceleration_detected), 2),
                                                                "length": L, "width": W, "height": H}},
                       "sensors": SENSORS, "perceivedObjects": objs, "numberOfPerceivedObjects": len(objs),
                       "scenarioID": sid, "timestep": tick}
                lab = LABEL.get(int(s.label_detected), f"ref5_t{int(s.label_detected)}")
                labs[lab] += 1
                stats[lab] += 1
                fp.write(json.dumps(rec) + "\n")
                fa.write(json.dumps({"timestep": tick, "stationID": st, "label": lab, "trueStationID": st, "objects": aobjs}) + "\n")
        man.append({"scenario_id": sid, "kaynak": "ref5", "n_records": sum(labs.values()), **{f"n_{k}": v for k, v in labs.items()}})
        print(sid, dict(labs), flush=True)
    keys = sorted({k for r in man for k in r})
    with open(a.out / "ref5_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(man)
    print("toplam", dict(stats), "| etiketi zamanla degisen gonderen:", int((lab_change > 1).sum()), "/", len(lab_change),
          "| senaryo:", len(man), "| tek basina kalan (atilan):", dict(dropped))


if __name__ == "__main__":
    main()
