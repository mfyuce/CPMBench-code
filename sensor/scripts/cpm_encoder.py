"""
CPM encoder (serbest JSON; alanlar ETSI TS 103 324 CPM'i izler). Ham JSON standarda UYUMLU DEGILDIR:
uyum yalniz scripts/asn1_cpm.py esleme katmani uzerinden, belgelenen kayiplarla (docs/E7_alan_esleme.md).
CARLA actor bilgilerini CPM mesajına donusturur.
"""

import json
import math
import time
from dataclasses import dataclass, field, asdict
from typing import List, Optional


# --- CPM veri yapilari (ETSI TS 103 324 alan adlari) ---

@dataclass
class ReferencePosition:
    latitude: float   # degrees WGS84
    longitude: float  # degrees WGS84
    altitude: float   # metres


@dataclass
class ManagementContainer:
    stationID: int
    referencePosition: ReferencePosition
    generationDeltaTime: int   # TAI ms mod 65536


@dataclass
class VehicleData:
    speed: float           # m/s
    heading: float         # degrees [0, 360)
    acceleration: float    # m/s^2
    length: float          # metres
    width: float           # metres
    height: float          # metres


@dataclass
class StationDataContainer:
    vehicleData: VehicleData


@dataclass
class SensorInfo:
    sensorID: int
    sensorType: str      # "lidar" | "camera" | "radar"
    range_m: float
    # sensor deneyi (S1 2.2): gonderen cercevesinde gorus acisi (derece, [0, 360), baslangictan bitise artan yonde) ve montaj (m).
    # None = eski kayit: daire bolge; cpm_to_dict bu alanlari o zaman YAZMAZ.
    fov_start_deg: Optional[float] = None
    fov_end_deg: Optional[float] = None
    mount_x: Optional[float] = None
    mount_y: Optional[float] = None


@dataclass
class PerceivedObject:
    objectID: int
    xDistance: float     # metres, longitudinal
    yDistance: float     # metres, lateral
    zDistance: float     # metres, vertical
    xSpeed: float        # m/s
    ySpeed: float        # m/s
    objectClassification: str  # "vehicle","pedestrian","bicycle","unknown"
    detectionConfidence: float  # [0.0, 1.0]
    # Ground truth (not in ETSI spec — sadece dataset icin)
    groundTruthID: Optional[int] = None
    isMalicious: bool = False
    attackType: Optional[str] = None
    sensorIDs: Optional[List[int]] = None       # sensor deneyi: nesneyi olcen sensorler; None ise yazilmaz


@dataclass
class CPM:
    protocolVersion: int = 2
    messageID: int = 14          # ETSI CPM messageID
    stationID: int = 0
    generationDeltaTime: int = 0
    managementContainer: Optional[ManagementContainer] = None
    stationDataContainer: Optional[StationDataContainer] = None
    sensors: List[SensorInfo] = field(default_factory=list)
    perceivedObjects: List[PerceivedObject] = field(default_factory=list)
    numberOfPerceivedObjects: int = 0
    # Dataset metadata (ETSI disinda)
    scenarioID: str = ""
    timestep: int = 0
    label: str = "benign"        # benign | attack_type


# --- Koordinat donusturuculeri ---

def carla_to_wgs84(x: float, y: float, z: float,
                   origin_lat: float = 48.8566, origin_lon: float = 2.3522):
    """CARLA lokal koordinatlarini (metre) sentetik WGS84'e donusturur.
    Origin sentetik bir referans (default: Paris)—gercek dunyaya referans
    DEGIL. Real-world usage icin CARLA'nin GNSS sensor outputunu kullan
    (encode_cpm'de gnss_reading parametresi).
    """
    R = 6378137.0
    lat = origin_lat + (y / R) * (180.0 / math.pi)
    lon = origin_lon + (x / (R * math.cos(math.radians(origin_lat)))) * (180.0 / math.pi)
    return lat, lon, z


def carla_heading_to_etsi(carla_yaw: float) -> float:
    """CARLA yaw (derece, kuzey=0, saat yonu pozitif) -> ETSI heading."""
    heading = (90.0 - carla_yaw) % 360.0
    return heading


def relative_position(ego_x, ego_y, ego_yaw, obj_x, obj_y):
    """Nesnenin ego araca gore lokal koordinatlarini hesaplar (ETSI xDistance/yDistance)."""
    dx = obj_x - ego_x
    dy = obj_y - ego_y
    angle_rad = math.radians(ego_yaw)
    x_local = dx * math.cos(angle_rad) + dy * math.sin(angle_rad)
    y_local = -dx * math.sin(angle_rad) + dy * math.cos(angle_rad)
    return x_local, y_local


# --- Gonderene yerel nesne kimligi (ETSI ObjectId 0..65535) ---
# Eskiden objectID = CARLA actor.id idi: gonderenler arasi ortak kimlik oracle gibi calisiyordu
# ve ghost/FDI kimlikleri (>65535) ayirt ediciydi. Simdi her (senaryo, gonderen) icin rastgele,
# kalici, 0..65535 icinde cakismasiz eslesme; gercek kimlik yalniz groundTruthID (annotation).
_LOCAL_IDS: dict = {}   # (senaryo, gonderen) -> (Random, {actor_id: yerel_id})


def local_object_id(scenario_id: str, station_id: int, actor_id: int) -> int:
    import random
    key = (scenario_id, station_id)
    if key not in _LOCAL_IDS:
        _LOCAL_IDS[key] = (random.Random(f"{scenario_id}|{station_id}"), {})
    rng, m = _LOCAL_IDS[key]
    if actor_id not in m:
        used = set(m.values())
        cand = rng.randint(0, 65535)
        while cand in used:
            cand = rng.randint(0, 65535)
        m[actor_id] = cand
    return m[actor_id]


# --- CPM uretimi ---

SENSOR_CONFIG = [
    SensorInfo(sensorID=1, sensorType="lidar",  range_m=50.0),
    SensorInfo(sensorID=2, sensorType="camera", range_m=40.0),
    SensorInfo(sensorID=3, sensorType="radar",  range_m=80.0),
]

CARLA_TYPE_MAP = {
    # CARLA adlari `vehicle.<marka>.<model>`; eski "vehicle.car" oneki yalniz carlamotors'a uyuyor, gerisi "unknown" kaliyordu (docs/T1_iz.md).
    # Uretici yalniz 4 tekerlekli araclari cagirir (cp_scenario_gen); iki tekerlekli eklenirse burada ayrilmali.
    "vehicle.":            "vehicle",
    "walker.pedestrian":   "pedestrian",
}


def encode_cpm(ego_actor, detected_actors, sim_time: float,
               scenario_id: str = "", timestep: int = 0,
               attack_label: str = "benign",
               gnss_noise_std: float = 0.5,
               gnss_reading=None,
               visible_actor_ids=None,
               acceleration=None) -> CPM:
    """CARLA actor bilgilerinden tam bir CPM olusturur.

    gnss_reading: (lat, lon, alt) tuple — sensor.other.gnss output. None ise
        ground-truth ego location + Gaussian noise fallback.
    visible_actor_ids: LiDAR'in goren actor.id set'i. None ise occlusion filtresi
        atlanır, tum detected_actors raporlanır (legacy behaviour).
    acceleration: m/s^2 magnitude. None ise ego_actor.get_acceleration() kullanilir
        (Traffic Manager autopilot araclarda 0 dondurur; caller finite-diff verir)."""
    import random
    import numpy as np

    if not ego_actor.is_alive:
        raise RuntimeError(f"ego {ego_actor.id} is not alive")

    ego_loc = ego_actor.get_location()
    ego_vel = ego_actor.get_velocity()
    ego_tf = ego_actor.get_transform()
    ego_bb = ego_actor.bounding_box

    # Pozisyon: carla_to_wgs84 ile Paris-ETSI projection.
    # CARLA GNSS sensor map georef'i Paris degil -> sensor cache (~0, ~0)
    # veriyor. gnss_reading parametresi imza-uyumu icin tutulur ama kullanilmaz.
    _ = gnss_reading  # noqa
    lat, lon, alt = carla_to_wgs84(
        ego_loc.x + random.gauss(0, gnss_noise_std),
        ego_loc.y + random.gauss(0, gnss_noise_std),
        ego_loc.z
    )

    speed = math.sqrt(ego_vel.x**2 + ego_vel.y**2)
    heading = carla_heading_to_etsi(ego_tf.rotation.yaw)

    if acceleration is not None:
        acc = float(acceleration)
    else:
        ego_acc = ego_actor.get_acceleration()
        acc = math.sqrt(ego_acc.x**2 + ego_acc.y**2)

    management = ManagementContainer(
        stationID=ego_actor.id,
        referencePosition=ReferencePosition(lat, lon, alt),
        generationDeltaTime=int(sim_time * 1000) % 65536,
    )

    station_data = StationDataContainer(
        vehicleData=VehicleData(
            speed=round(speed, 2),
            heading=round(heading, 1),
            acceleration=acc,
            length=round(ego_bb.extent.x * 2, 2),
            width=round(ego_bb.extent.y * 2, 2),
            height=round(ego_bb.extent.z * 2, 2),
        )
    )

    perceived = []
    for actor in detected_actors:
        if actor.id == ego_actor.id:
            continue
        if not actor.is_alive:
            continue
        # LiDAR-occlusion filtresi: sensor goremiyorsa rapor etme.
        if visible_actor_ids is not None and actor.id not in visible_actor_ids:
            continue
        try:
            obj_loc = actor.get_location()
            obj_vel = actor.get_velocity()
            obj_bb = actor.bounding_box
        except Exception:
            continue

        x_rel, y_rel = relative_position(
            ego_loc.x, ego_loc.y, ego_tf.rotation.yaw,
            obj_loc.x, obj_loc.y
        )
        dist = math.sqrt(x_rel**2 + y_rel**2)
        if dist > 80.0:   # max sensor range
            continue

        type_id = actor.type_id
        obj_class = "unknown"
        for prefix, cls in CARLA_TYPE_MAP.items():
            if type_id.startswith(prefix):
                obj_class = cls
                break

        obj_speed_x = obj_vel.x * math.cos(math.radians(ego_tf.rotation.yaw)) + \
                      obj_vel.y * math.sin(math.radians(ego_tf.rotation.yaw))
        obj_speed_y = -obj_vel.x * math.sin(math.radians(ego_tf.rotation.yaw)) + \
                      obj_vel.y * math.cos(math.radians(ego_tf.rotation.yaw))

        # Gurultu: mesafe arttikca daha fazla
        noise_scale = 0.1 + 0.02 * dist
        x_noise = random.gauss(0, noise_scale)
        y_noise = random.gauss(0, noise_scale)

        confidence = max(0.6, min(1.0, 1.0 - 0.005 * dist + random.gauss(0, 0.05)))

        perceived.append(PerceivedObject(
            objectID=local_object_id(scenario_id, ego_actor.id, actor.id),
            xDistance=round(x_rel + x_noise, 2),
            yDistance=round(y_rel + y_noise, 2),
            zDistance=round(obj_loc.z - ego_loc.z, 2),
            xSpeed=round(obj_speed_x, 2),
            ySpeed=round(obj_speed_y, 2),
            objectClassification=obj_class,
            detectionConfidence=round(confidence, 3),
            groundTruthID=actor.id,
        ))

    cpm = CPM(
        stationID=ego_actor.id,
        generationDeltaTime=int(sim_time * 1000) % 65536,
        managementContainer=management,
        stationDataContainer=station_data,
        sensors=SENSOR_CONFIG,
        perceivedObjects=perceived,
        numberOfPerceivedObjects=len(perceived),
        scenarioID=scenario_id,
        timestep=timestep,
        label=attack_label,
    )
    return cpm


OPTIONAL_FIELDS = {"sensors": ("fov_start_deg", "fov_end_deg", "mount_x", "mount_y"), "perceivedObjects": ("sensorIDs",)}


def cpm_to_dict(cpm: CPM) -> dict:
    d = asdict(cpm)
    for part, names in OPTIONAL_FIELDS.items():          # eski kayitlarin bicimi birebir ayni kalir
        for x in d[part]:
            for k in names:
                if x[k] is None:
                    del x[k]
    return d


def cpm_from_dict(d: dict) -> CPM:
    """cpm_to_dict'in tersi (cevrimdisi enjeksiyon icin)."""
    mc = d.get("managementContainer")
    sd = d.get("stationDataContainer")
    return CPM(
        protocolVersion=d.get("protocolVersion", 2),
        messageID=d.get("messageID", 14),
        stationID=d["stationID"],
        generationDeltaTime=d["generationDeltaTime"],
        managementContainer=None if mc is None else ManagementContainer(
            stationID=mc["stationID"],
            referencePosition=ReferencePosition(**mc["referencePosition"]),
            generationDeltaTime=mc["generationDeltaTime"]),
        stationDataContainer=None if sd is None else StationDataContainer(
            vehicleData=VehicleData(**sd["vehicleData"])),
        sensors=[SensorInfo(**x) for x in d.get("sensors", [])],
        perceivedObjects=[PerceivedObject(**o) for o in d.get("perceivedObjects", [])],
        numberOfPerceivedObjects=d.get("numberOfPerceivedObjects", len(d.get("perceivedObjects", []))),
        scenarioID=d.get("scenarioID", ""),
        timestep=d.get("timestep", 0),
        label=d.get("label", "benign"),
    )


def cpm_to_json(cpm: CPM) -> str:
    return json.dumps(cpm_to_dict(cpm), ensure_ascii=False)
