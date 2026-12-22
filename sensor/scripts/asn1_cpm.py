"""
E7: CPMBench JSON kaydi <-> ETSI TS 103 324 v2.1.1 CPM (ASN.1 UPER) dogrulama katmani.

Bu modul `cpm_encoder.py`dan BAGIMSIZDIR: resmi ASN.1 modullerini (third_party/etsi_asn1/) asn1tools ile
derler, yayimlanan v3 kaydini (alicinin gordugu alanlar; etiket/oracle alanlari yok) bir
`CollectivePerceptionMessage` degerine esler, UPER ile kodlar/cozer ve fiziksel birimlere geri cevirir.
Alan eslemesi ve bulgular: docs/E7_alan_esleme.md.

Tasarim kurallari
- Hicbir deger SESSIZCE kirpilmaz. Aralik disi deger, ASN.1'in kendi tasma isaretcisine (outOfRange)
  cekilir ve `Stats.clipped[alan]` icinde sayilir. Isaretci olmayan alanlarda (ID, sayac) ValueError.
- Niceleme: en yakin tam sayiya yuvarlama (ASN.1 aciklamasi "<= n*birim ve > (n-1)*birim" der; bu
  tavan (ceil) anlamina gelir, ama yuvarlama hata ustunu yariya indirir; secim tabloda belgeli).
- CPM'de karsiligi olmayan alanlar ATLANIR (bkz. UNMAPPED); atlanan alan sayilmaz, kodlanmaz.
- Guven (confidence) alanlari: kayitta tahmini hata yok -> 'unavailable' (uydurma deger yok).
- Sentetik alanlar (kayitta olmayan, zorunlu): referenceTime, measurementDeltaTime, shadowingApplies.

CLI: python scripts/asn1_cpm.py --check <dizin_ya_da_dosya> [--max N]   (N: dosya basina kayit)
"""

import argparse
import functools
import itertools
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterator, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from annotations import iter_public, scenario_files  # noqa: E402
from world_frame import ego_yaw  # noqa: E402  (tek kaynak: ETSI heading -> ENU x ekseni yonu)

ROOT = Path(__file__).resolve().parent.parent
ASN_DIR = ROOT / "third_party" / "etsi_asn1"
CPM_DIR = ASN_DIR / "cpm_ts103324_v2.1.1" / "asn"
CDD_FILE = ASN_DIR / "cdd_ts102894_2_55ae879" / "ETSI-ITS-CDD.asn"

# --- Sentetik zaman tabanı --------------------------------------------------------------------
# TimestampIts: 2004-01-01 00:00 UTC'den ms. Sentetik taban: 2026-01-01 (8036 gun * 86.4e6 ms;
# artik saniye YOK SAYILDI), 65536 ms'nin katina asagi yuvarlandi ki
# referenceTime mod 65536 == generationDeltaTime (= timestep*100 mod 65536) olsun.
_DAYS_2004_TO_2026 = 8036
REFERENCE_TIME_BASE_MS = (_DAYS_2004_TO_2026 * 86_400_000 // 65536) * 65536
TIMESTEP_MS = 100  # 10 Hz tik

PROTOCOL_VERSION = 2
MESSAGE_ID_CPM = 14

# Kayitta olup CPM v2.1.1'de karsiligi OLMAYAN alanlar (ASN.1'den dogrulandi) -> kodlamada atlanir.
UNMAPPED = {
    "stationDataContainer.vehicleData.speed": "OriginatingVehicleContainer yalniz orientationAngle/pitch/roll/trailerDataSet icerir",
    "stationDataContainer.vehicleData.acceleration": "OriginatingVehicleContainer'da ivme yok",
    "stationDataContainer.vehicleData.length": "OriginatingVehicleContainer'da gonderen boyutu yok (trailerDataSet yalniz romork)",
    "stationDataContainer.vehicleData.width": "ayni",
    "stationDataContainer.vehicleData.height": "ayni",
    "generationDeltaTime": "CPM v2'de yok (v1 alani); referenceTime (TimestampIts) yerine gecti",
    "managementContainer.generationDeltaTime": "ayni",
    "managementContainer.stationID": "yalniz ItsPduHeader.stationId'de (kopya)",
    "scenarioID": "benchmark meta verisi (mesaj icerigi degil)",
    "timestep": "yalniz sentetik referenceTime'i uretmek icin kullanilir",
}

_CLASS_TO_ASN = {
    "vehicle": ("vehicleSubClass", 0),                               # TrafficParticipantType unknown(0)
    "pedestrian": ("vruSubClass", ("pedestrian", "unavailable")),
    "bicycle": ("vruSubClass", ("bicyclistAndLightVruVehicle", "bicyclist")),
    "motorcycle": ("vruSubClass", ("motorcyclist", "motorcycle")),    # yalniz sensorlu kayit
    "unknown": ("otherSubClass", 0),                                 # OtherSubClass unknown(0)
}
_SENSOR_TO_ASN = {"lidar": 2, "camera": 3, "radar": 1}              # SensorType: lidar/monovideo/radar
_ASN_TO_SENSOR = {v: k for k, v in _SENSOR_TO_ASN.items()}


class Stats:
    """Kodlama sirasinda sayaclar: kirpma, sentinel, niceleme."""

    def __init__(self):
        self.clipped = Counter()      # alan -> ASN.1 outOfRange isaretcisine cekilen deger sayisi
        self.unavailable = Counter()  # alan -> None/NaN nedeniyle 'unavailable'
        self.notes = Counter()        # diger (ornek: numberOfPerceivedObjects uyusmazligi)


def _need(stats):
    return stats if stats is not None else Stats()


def _quant(v, scale, lo, hi, field, stats, unavail=None):
    """v*scale -> tam sayi. n<=lo veya n>=hi: isaretciye cek ve say. None/NaN: unavail ya da hata."""
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        if unavail is None:
            raise ValueError(f"{field}: deger yok ve 'unavailable' isaretcisi tanimli degil")
        stats.unavailable[field] += 1
        return unavail
    n = int(round(v * scale))
    if n <= lo:
        stats.clipped[field] += 1
        return lo
    if n >= hi:
        stats.clipped[field] += 1
        return hi
    return n


# --- ASN.1 derleme ----------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def compile_spec():
    """5 CPM modulu + CDD, UPER. Onbellekli (surec basina bir kez)."""
    import asn1tools  # gec import: kurulu degilse yalniz bu fonksiyon patlar
    files = sorted(str(p) for p in CPM_DIR.glob("*.asn")) + [str(CDD_FILE)]
    return asn1tools.compile_files(files, "uper")


# --- JSON kaydi -> ASN.1 degeri ----------------------------------------------------------------
def _angle_0_1deg(deg, field, stats):
    """Derece (kuzeyden saat yonu) -> 0..3599 (0.1 derece); 3600'e yuvarlanirsa 0'a sar."""
    if deg is None or not math.isfinite(deg):
        stats.unavailable[field] += 1
        return 3601
    return int(round((deg % 360.0) * 10)) % 3600


def _rot(x, y, yaw):
    """Ego -> ENU (x=Dogu, y=Kuzey) donusu; None/NaN bilesen aynen gecer (sonra 'unavailable')."""
    if x is None or y is None:
        return x, y
    c, s = math.cos(yaw), math.sin(yaw)
    return x * c - y * s, x * s + y * c


def _object_to_asn(o: dict, stats: Stats, yaw: float) -> dict:
    oid = o["objectID"]
    if not (isinstance(oid, int) and 0 <= oid <= 65535):
        stats.clipped["objectID"] += 1  # kirpilmaz: kodlanamaz
        raise ValueError(f"objectID {oid} Identifier2B (0..65535) disinda")
    L = lambda v, f: _quant(v, 100, -131072, 131071, f, stats)          # CartesianCoordinateLarge, 0.01 m
    V = lambda v, f: _quant(v, 100, -16383, 16382, f, stats, 16383)     # VelocityComponentValue, 0.01 m/s
    # Cerceve: CPM-PerceivedObjectContainer.asn "x=East, y=North, z=vertical"; kayit ego cercevesinde
    # (x ileri). Referans nokta gonderenin kendisi: yalniz donme, oteleme yok. z degismez.
    ex, ey = _rot(o["xDistance"], o["yDistance"], yaw)
    vx, vy = _rot(o["xSpeed"], o["ySpeed"], yaw)
    pos = {"xCoordinate": {"value": L(ex, "object.xDistance"), "confidence": 4096},
           "yCoordinate": {"value": L(ey, "object.yDistance"), "confidence": 4096}}
    if o.get("zDistance") is not None:
        pos["zCoordinate"] = {"value": L(o["zDistance"], "object.zDistance"), "confidence": 4096}
    vel = ("cartesianVelocity", {
        "xVelocity": {"value": V(vx, "object.xSpeed"), "confidence": 127},
        "yVelocity": {"value": V(vy, "object.ySpeed"), "confidence": 127}})
    cls = o["objectClassification"]
    if cls not in _CLASS_TO_ASN:
        stats.notes["bilinmeyen_sinif->otherSubClass"] += 1
        cls = "unknown"
    # Algi kalitesi 0..15 (ObjectPerceptionQuality); detectionConfidence [0,1] -> 15*c
    q = _quant(o["detectionConfidence"], 15, -1, 16, "object.detectionConfidence", stats, None)
    q = min(max(q, 0), 15)  # -1/16 isaretcisi gecerli degil: aralik [0,15]; kirpma yukarida sayildi
    out = {
        "objectId": oid,
        "measurementDeltaTime": 0,  # SENTETIK: kayitta nesne olcum zamani ofseti yok
        "position": pos,
        "velocity": vel,
        "objectPerceptionQuality": q,
        "classification": [{"objectClass": _CLASS_TO_ASN[cls], "confidence": 101}],  # 101 = unavailable
    }
    if "sensorIDs" in o:                                                  # sensorlu kayit; SequenceOfIdentifier1B SIZE(1..128)
        ids = o["sensorIDs"]
        if not ids or len(set(ids)) != len(ids) or not all(isinstance(i, int) and 0 <= i <= 255 for i in ids):
            raise ValueError(f"objectID {oid}: gecersiz sensorIDs {ids}")
        out["sensorIdList"] = list(ids)
    return out


def _region_to_asn(s: dict, stats: Stats) -> tuple:
    """Ilan edilen algi bolgesi, gonderenin GOVDE cercevesinde (TS 103 324 md. 7.1.6: arac sensorunde govdeye bagli cerceve, ENU degil).
    Acili sensor -> radialShapes: acilari CartesianAngleValue (x ileri, sag el), kaydin cercevesiyle ayni; `radial` secilmedi, acilari tip
    olarak kuzeyden saat yonunde. 360 derece ya da acisiz (R1) kayit -> circular; montaj noktasi kayitta varsa yazilir."""
    rng = max(_quant(s["range_m"], 10, -1, 4095, "sensor.range_m", stats), 0)                        # StandardLength12b, 0.1 m
    has = [k in s for k in ("fov_start_deg", "fov_end_deg")]
    if has[0] != has[1]:
        raise ValueError(f"sensorID {s['sensorID']}: gorus acisinin yalniz bir ucu var")
    if has[0]:
        if "mount_x" not in s:
            raise ValueError(f"sensorID {s['sensorID']}: acili sensorde montaj noktasi yok")
        C = lambda k: _quant(s[k], 100, -3094, 1001, f"sensor.{k}", stats)                            # CartesianCoordinateSmall, 0.01 m
        ang = [_angle_0_1deg(s[k], f"sensor.{k}", stats) for k in ("fov_start_deg", "fov_end_deg")]
        return "radialShapes", {"refPointId": 0, "xCoordinate": C("mount_x"), "yCoordinate": C("mount_y"), "radialShapesList": [
            {"range": rng, "horizontalOpeningAngleStart": ang[0], "horizontalOpeningAngleEnd": ang[1]}]}
    shape = {"radius": rng}
    if "mount_x" in s:
        shape["shapeReferencePoint"] = {f"{a}Coordinate": _quant(s[f"mount_{a}"], 100, -32768, 32767, f"sensor.mount_{a}", stats) for a in "xy"}
    return "circular", shape


def _region_from_asn(shape) -> dict:
    """_region_to_asn'in tersi; tasma isaretcisi -> None."""
    if not shape:
        return {"range_m": None}
    kind, d = shape
    m = lambda v, lo, hi: None if v in (lo, hi) else v / 100.0
    if kind == "circular":
        out, p = {"range_m": d["radius"] / 10.0}, d.get("shapeReferencePoint")
        if p:
            out.update({f"mount_{a}": m(p[f"{a}Coordinate"], -32768, 32767) for a in "xy"})
        return out
    if kind != "radialShapes" or len(d["radialShapesList"]) != 1:
        return {"range_m": None}
    r = d["radialShapesList"][0]
    deg = lambda v: None if v >= 3600 else v / 10.0
    return {"range_m": r["range"] / 10.0, "fov_start_deg": deg(r["horizontalOpeningAngleStart"]), "fov_end_deg": deg(r["horizontalOpeningAngleEnd"]),
            "mount_x": m(d["xCoordinate"], -3094, 1001), "mount_y": m(d["yCoordinate"], -3094, 1001)}


def record_to_asn1(rec: dict, stats: Optional[Stats] = None) -> dict:
    """Yayimlanan v3 kaydi -> CollectivePerceptionMessage degeri (asn1tools sozlugu)."""
    stats = _need(stats)
    sid = rec["stationID"]
    if not (isinstance(sid, int) and 0 <= sid <= 4294967295):
        stats.clipped["stationID"] += 1
        raise ValueError(f"stationID {sid} StationId disinda")
    rp = rec["managementContainer"]["referencePosition"]
    lat = _quant(rp["latitude"], 1e7, -900000001, 900000000, "referencePosition.latitude", stats, 900000001)
    lon = _quant(rp["longitude"], 1e7, -1800000000, 1800000000, "referencePosition.longitude", stats, 1800000001)
    alt = _quant(rp["altitude"], 100, -100000, 800000, "referencePosition.altitude", stats, 800001)
    mgmt = {
        "referenceTime": REFERENCE_TIME_BASE_MS + int(rec["timestep"]) * TIMESTEP_MS,  # SENTETIK
        "referencePosition": {
            "latitude": lat, "longitude": lon,
            "positionConfidenceEllipse": {"semiMajorConfidence": 4095, "semiMinorConfidence": 4095,
                                          "semiMajorOrientation": 3601},
            "altitude": {"altitudeValue": alt, "altitudeConfidence": "unavailable"}},
    }
    heading = rec["stationDataContainer"]["vehicleData"]["heading"]
    # Nesneleri dondurmek icin gonderen yonu (CAM+CPM alici varsayimi: heading CAM'den). Kodlanan
    # (0.1 derece nicelenmis) deger kullanilir ki ters donus ayni acidan yapilsin.
    hq = _angle_0_1deg(heading, "vehicleData.heading", stats)
    if hq > 3599:
        raise ValueError("heading yok: nesneler ENU'ya cevrilemez")
    yaw = ego_yaw(hq / 10.0)
    containers = [{"containerId": 1, "containerData": {
        "orientationAngle": {"value": hq, "confidence": 127}}}]
    if rec.get("stationType") == 15:                    # RSU: kabinda yon alani yok; cercevesi zaten ENU olmali (heading 90)
        if hq != 900:
            raise ValueError("RSU kaydi ENU cercevesinde degil (heading 90 olmali)")
        containers = [{"containerId": 2, "containerData": {}}]
    sens = []
    for s in rec.get("sensors", []):
        t = s["sensorType"]
        if t not in _SENSOR_TO_ASN:
            raise ValueError(f"bilinmeyen sensorType {t!r}")
        sid_ = s["sensorID"]
        if not (isinstance(sid_, int) and 0 <= sid_ <= 255):
            raise ValueError(f"sensorID {sid_} Identifier1B disinda")
        sens.append({"sensorId": sid_, "sensorType": _SENSOR_TO_ASN[t], "perceptionRegionShape": _region_to_asn(s, stats),
                     "shadowingApplies": True})   # TS 103 324 7.1.6: golgede gecerli degilse True (LiDAR ortulur)
    if sens:
        containers.append({"containerId": 3, "containerData": sens})
    objs = [_object_to_asn(o, stats, yaw) for o in rec["perceivedObjects"]]
    n_claimed = rec.get("numberOfPerceivedObjects", len(objs))
    if n_claimed != len(objs):
        stats.notes["numberOfPerceivedObjects!=len(perceivedObjects)"] += 1
    if not (0 <= n_claimed <= 255) or len(objs) > 255:
        stats.clipped["numberOfPerceivedObjects"] += 1
        raise ValueError("nesne sayisi CardinalNumber1B/SIZE(0..255) disinda")
    containers.append({"containerId": 5, "containerData": {
        "numberOfPerceivedObjects": n_claimed, "perceivedObjects": objs}})
    return {"header": {"protocolVersion": PROTOCOL_VERSION, "messageId": MESSAGE_ID_CPM, "stationId": sid},
            "payload": {"managementContainer": mgmt, "cpmContainers": containers}}


# --- ASN.1 degeri -> fiziksel birimler ---------------------------------------------------------
def asn1_to_record_fields(value: dict) -> dict:
    """CPM degeri -> kayit benzeri fiziksel alanlar. Isaretci (outOfRange/unavailable) -> None."""
    h, p = value["header"], value["payload"]
    m = p["managementContainer"]
    rp = m["referencePosition"]
    none_if = lambda n, bad: None if n in bad else n
    lat = none_if(rp["latitude"], (900000001,))
    lon = none_if(rp["longitude"], (1800000001, -1800000000))
    alt = none_if(rp["altitude"]["altitudeValue"], (800001, 800000, -100000))
    out = {
        "stationID": h["stationId"],
        "protocolVersion": h["protocolVersion"], "messageID": h["messageId"],
        "referenceTime": m["referenceTime"],
        "generationDeltaTime": m["referenceTime"] % 65536,  # v1 alaninin turetilmis karsiligi
        "latitude": None if lat is None else lat / 1e7,
        "longitude": None if lon is None else lon / 1e7,
        "altitude": None if alt is None else alt / 100.0,
        "heading": None, "sensors": [], "perceivedObjects": [], "numberOfPerceivedObjects": None,
    }
    yaw = None
    for c in p["cpmContainers"]:
        if c["containerId"] == 2:
            yaw, out["heading"] = 0.0, 90.0
        if c["containerId"] == 1 and c["containerData"]["orientationAngle"]["value"] < 3600:
            yaw = ego_yaw(c["containerData"]["orientationAngle"]["value"] / 10.0)
    inv_cls = {v: k for k, v in _CLASS_TO_ASN.items()}
    for c in p["cpmContainers"]:
        cid, d = c["containerId"], c["containerData"]
        if cid == 1:
            a = d["orientationAngle"]["value"]
            out["heading"] = None if a in (3600, 3601) else a / 10.0
        elif cid == 3:
            for s in d:
                out["sensors"].append({"sensorID": s["sensorId"],
                                       "sensorType": _ASN_TO_SENSOR.get(s["sensorType"], f"asn:{s['sensorType']}"),
                                       **_region_from_asn(s.get("perceptionRegionShape"))})
        elif cid == 5:
            out["numberOfPerceivedObjects"] = d["numberOfPerceivedObjects"]
            for o in d["perceivedObjects"]:
                co = lambda c_: None if c_["value"] in (-131072, 131071) else c_["value"] / 100.0
                vl = lambda c_: None if c_["value"] in (-16383, 16382, 16383) else c_["value"] / 100.0
                pos, vel = o["position"], o["velocity"][1]
                cl = o["classification"][0]["objectClass"]
                # ENU -> ego (ters donme). Heading yoksa ya da bilesen isaretciyse None.
                def back(a, b):
                    if a is None or b is None or yaw is None:
                        return None, None
                    cs, sn = math.cos(yaw), math.sin(yaw)
                    return a * cs + b * sn, -a * sn + b * cs
                ex, ey = back(co(pos["xCoordinate"]), co(pos["yCoordinate"]))
                evx, evy = back(vl(vel["xVelocity"]), vl(vel["yVelocity"]))
                out["perceivedObjects"].append({
                    "objectID": o["objectId"],
                    "xDistance": ex, "yDistance": ey,
                    "zDistance": co(pos["zCoordinate"]) if "zCoordinate" in pos else None,
                    "xSpeed": evx, "ySpeed": evy,
                    "objectClassification": inv_cls.get((cl[0], cl[1]), f"asn:{cl}"),
                    "detectionConfidence": o["objectPerceptionQuality"] / 15.0,
                    **({"sensorIDs": list(o["sensorIdList"])} if "sensorIdList" in o else {})})
    return out


_CONTAINER_TYPE = {1: "OriginatingVehicleContainer", 2: "OriginatingRsuContainer", 3: "SensorInformationContainer",
                   5: "PerceivedObjectContainer"}


def value_to_bytes(val: dict) -> bytes:
    """Deger sozlugu -> UPER. CpmContainers bir ASN.1 sinifi (open type): containerData once kendi
    tipiyle ayri kodlanip bayt olarak gomulur (asn1tools'un bekledigi bicim)."""
    spec = compile_spec()
    wire = {"header": val["header"], "payload": dict(val["payload"])}
    wire["payload"]["cpmContainers"] = [
        {"containerId": c["containerId"],
         "containerData": spec.encode(_CONTAINER_TYPE[c["containerId"]], c["containerData"])}
        for c in val["payload"]["cpmContainers"]]
    return spec.encode("CollectivePerceptionMessage", wire)


def bytes_to_value(data: bytes) -> dict:
    """UPER -> deger sozlugu (open type icerikleri de acilir)."""
    spec = compile_spec()
    wire = spec.decode("CollectivePerceptionMessage", data)
    wire["payload"]["cpmContainers"] = [
        {"containerId": c["containerId"],
         "containerData": spec.decode(_CONTAINER_TYPE[c["containerId"]], c["containerData"])}
        for c in wire["payload"]["cpmContainers"]]
    return wire


def encode(rec: dict, stats: Optional[Stats] = None) -> bytes:
    return value_to_bytes(record_to_asn1(rec, stats))


def decode(data: bytes) -> dict:
    return bytes_to_value(data)


# --- Dogrulama (CLI) ---------------------------------------------------------------------------
# Teorik niceleme ust sinirlari (yari LSB): alan -> (sinir, birim)
BOUNDS = {
    "latitude": (0.5e-7, "derece"), "longitude": (0.5e-7, "derece"), "altitude": (0.005, "m"),
    "heading": (0.05, "derece"), "range_m": (0.05, "m"),
    "fov_start_deg": (0.05, "derece"), "fov_end_deg": (0.05, "derece"), "mount_x": (0.005, "m"), "mount_y": (0.005, "m"),
    "xDistance": (0.005 * math.sqrt(2), "m"), "yDistance": (0.005 * math.sqrt(2), "m"),
    "zDistance": (0.005, "m"),
    "xSpeed": (0.005 * math.sqrt(2), "m/s"), "ySpeed": (0.005 * math.sqrt(2), "m/s"), "detectionConfidence": (1 / 30, "-"),
}


def _circ(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def iter_records(path: Path, max_per_file: Optional[int]) -> Iterator[dict]:
    files = [path] if path.is_file() else sorted(f for d in {p.parent for p in path.rglob("*.jsonl*")} for f in scenario_files(d))
    for f in files:
        yield from itertools.islice(iter_public(f), max_per_file)


def check(path: Path, max_per_file: Optional[int] = None) -> dict:
    """Her kaydi kodla/coz; sonuc sozlugu dondur (yazdirma yok)."""
    compile_spec()
    stats = Stats()
    n = n_ok = n_fail = n_exact = n_field_mismatch = 0
    sizes: List[int] = []
    max_err: Dict[str, float] = {}
    failures = Counter()
    for rec in iter_records(path, max_per_file):
        n += 1
        try:
            val = record_to_asn1(rec, stats)
            data = value_to_bytes(val)
            back = bytes_to_value(data)
        except Exception as e:  # kodlanamayan kayit: say, nedenini kaydet
            n_fail += 1
            failures[str(e)[:80]] += 1
            continue
        n_ok += 1
        sizes.append(len(data))
        if back == val:
            n_exact += 1
        else:
            n_field_mismatch += 1
        f = asn1_to_record_fields(back)
        rp = rec["managementContainer"]["referencePosition"]
        pairs = [("latitude", rp["latitude"], f["latitude"]), ("longitude", rp["longitude"], f["longitude"]),
                 ("altitude", rp["altitude"], f["altitude"])]
        pairs.append(("heading", rec["stationDataContainer"]["vehicleData"]["heading"], f["heading"]))
        own = rec.get("sensors", [])                                      # ETSI akisinda liste ~1 s'de bir
        n_field_mismatch += len(own) != len(f["sensors"])
        for s0, s1 in zip(own, f["sensors"]):
            n_field_mismatch += set(s0) != set(s1) or (s0["sensorID"], s0["sensorType"]) != (s1["sensorID"], s1["sensorType"])
            pairs += [(k, s0[k], s1.get(k)) for k in s0 if k not in ("sensorID", "sensorType")]
        for o0, o1 in zip(rec["perceivedObjects"], f["perceivedObjects"]):
            for k in ("xDistance", "yDistance", "zDistance", "xSpeed", "ySpeed", "detectionConfidence"):
                pairs.append((k, o0[k], o1[k]))
            if o0["objectID"] != o1["objectID"] or o0["objectClassification"] != o1["objectClassification"] \
                    or o0.get("sensorIDs") != o1.get("sensorIDs"):
                n_field_mismatch += 1
        for k, a, b in pairs:
            if a is None or b is None:
                continue  # isaretci: kirpma sayaci zaten tutuyor
            e = _circ(a, b) if k in ("heading", "fov_start_deg", "fov_end_deg") else abs(a - b)
            max_err[k] = max(max_err.get(k, 0.0), e)
        if f["generationDeltaTime"] != rec["generationDeltaTime"]:
            stats.notes["generationDeltaTime_turetilen_farkli"] += 1
    return {"n": n, "n_ok": n_ok, "n_fail": n_fail, "n_exact": n_exact, "n_field_mismatch": n_field_mismatch,
            "sizes": sizes, "max_err": max_err, "failures": failures, "stats": stats}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CPMBench kaydi <-> ETSI TS 103 324 v2.1.1 UPER dogrulamasi (E7)")
    ap.add_argument("--check", required=True, type=Path, help="jsonl dosyasi veya dizin (.ann.jsonl atlanir)")
    ap.add_argument("--max", type=int, default=None, help="DOSYA BASINA en fazla N kayit")
    a = ap.parse_args(argv)
    r = check(a.check, a.max)
    sz = r["sizes"]
    print(f"kayit: {r['n']}  kodlanan: {r['n_ok']}  kodlanamayan: {r['n_fail']}")
    print(f"ASN.1 deger duzeyinde birebir gidis-donus: {r['n_exact']}/{r['n_ok']}"
          + (f" ({100 * r['n_exact'] / r['n_ok']:.2f}%)" if r["n_ok"] else "")
          + f"  | alan uyusmazligi (id/sinif dahil): {r['n_field_mismatch']}")
    if sz:
        s = sorted(sz)
        print(f"UPER boyutu (bayt): ort {sum(sz) / len(sz):.1f}  min {s[0]}  medyan {s[len(s) // 2]}  "
              f"p95 {s[int(0.95 * (len(s) - 1))]}  maks {s[-1]}")
    print("niceleme hatasi ust siniri (gozlenen / teorik yari-LSB):")
    for k, e in sorted(r["max_err"].items()):
        b, u = BOUNDS[k]
        print(f"  {k:22s} {e:.6g} / {b:.6g} {u}" + ("  ** SINIR ASILDI" if e > b * (1 + 1e-9) else ""))
    st = r["stats"]
    print(f"aralik disi (outOfRange isaretcisine cekilen, sayildi): {dict(st.clipped) or 0}")
    print(f"unavailable'a dusen (None/NaN): {dict(st.unavailable) or 0}")
    print(f"diger notlar: {dict(st.notes) or 0}")
    if r["failures"]:
        print(f"kodlanamayan nedenleri: {dict(r['failures'])}")
    print(f"CPM'e eslenemeyen alanlar (atlandi): {sorted(UNMAPPED)}")
    return 0 if r["n_fail"] == 0 and r["n_exact"] == r["n_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
