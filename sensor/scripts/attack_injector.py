"""
CP Misbehavior saldiri enjeksiyonu modulu.
ETSI TR 103 460 saldiri taksonomisinė uygun 6 saldiri tipi.
"""

import math
import random
import copy
from typing import Dict, List, Optional
from cpm_encoder import CPM, PerceivedObject, ManagementContainer, ReferencePosition
from world_frame import (ego_to_world_xy, world_to_ego_xy, ego_yaw, latlon_to_en, en_to_latlon)

SENSOR_RANGE_M = 80.0     # cpm_encoder.encode_cpm menzil siniri (benign nesneler >80 m raporlanmaz)
ID_MAX = 65535            # ETSI ObjectId 0..65535
TICK_S = 0.1
# E10.4 (Y6, denetim 8.3/8.4) saldiri modeli. "v3": eski (T2/T5 ofseti her mesajda yeniden cekilir, nesneler telafisiz, T5 gercek
# kimlik mesajlari "sybil" etiketli). "v4": T2/T5 puruzsuz kalici sahte iz (bir kez cekilen ofset, T2'de <= RAMP_MPS ile rampa,
# ardindan yavas donme), nesneler sahte poza gore yeniden ifade edilir (dunya konumlari dogru; sahte pozdan menzil disi kalan
# nesne dusurulur), T5 gercek kimlik mesajlari icerikce temiz oldugu icin benign. T1/T3/T4/T6 iki modelde ayni.
ATTACK_MODELS = ("v3", "v4")
RAMP_MPS = 2.0            # v4 T2: ofsetin devreye girme hizi ust siniri (m/s)
DRIFT_RAD_S = 0.02        # v4 T2/T5: ofset yonunun donme hizi ust siniri (rad/s)


def _conf_for_dist(rng: random.Random, dist: float) -> float:
    """Benign guven modeli (cpm_encoder): 1 - 0.005 d + N(0, 0.05), [0.6, 1]."""
    return round(max(0.6, min(1.0, 1.0 - 0.005 * dist + rng.gauss(0, 0.05))), 3)


def _free_id(rng: random.Random, used) -> int:
    while True:
        i = rng.randint(0, ID_MAX)
        if i not in used:
            return i


class Motion:
    """Uydurma aracin dunya hizi. `library` varsa ayni senaryoda raporlanan gercek bir aracin kayitli hiz dizisi, rastgele bir andan baslayarak
    ve rastgele aci kadar dondurulerek oynatilir (saldirgan gozledigi bir aracin hareketini kopyalar); dizi bitince iz biter. Eskiden hiz tam
    sabitti; hareket eden durust aracta hic olmaz (docs/T1_iz.md). Kutuphane yoksa (birim testleri) `fallback` hizi sabit kalir."""
    MIN_TICKS = 100

    def __init__(self, rng: random.Random, library, fallback):
        self.seq, self.i = [fallback], None
        if library:
            run = rng.choice(library)
            self.i = rng.randint(0, len(run) - self.MIN_TICKS)
            th = rng.uniform(0, 2 * math.pi)
            c, s = math.cos(th), math.sin(th)
            self.seq = [(x * c - y * s, x * s + y * c) for x, y in run[self.i:]]
            self.i = 0

    def step(self, ticks: int = 1):
        if self.i is not None:
            self.i += ticks

    @property
    def done(self) -> bool:
        return self.i is not None and self.i >= len(self.seq)

    @property
    def xy(self):
        return self.seq[min(self.i or 0, len(self.seq) - 1)]


def motion_library(records: List[dict]) -> List[list]:
    """Temiz kayitlarda raporlanan her (gonderen, nesne) icin kesintisiz, en az MIN_TICKS uzunlukta dunya hizi dizileri."""
    tr, runs = {}, []
    for r in sorted(records, key=lambda r: (r["timestep"], r["stationID"])):
        yaw = ego_yaw(r["stationDataContainer"]["vehicleData"]["heading"])
        c, s = math.cos(yaw), math.sin(yaw)
        for o in r["perceivedObjects"]:
            k, v = (r["stationID"], o["objectID"]), (o["xSpeed"] * c - o["ySpeed"] * s, o["xSpeed"] * s + o["ySpeed"] * c)
            t = tr.get(k)
            if t is None or r["timestep"] != t[0] + 1:
                t = tr[k] = [0, []]
                runs.append(t[1])
            t[0] = r["timestep"]
            t[1].append(v)
    return [x for x in runs if len(x) >= Motion.MIN_TICKS]


def sender_motion_library(records: List[dict]) -> List[list]:
    """motion_library'nin sensorlu kayittaki karsiligi: diziler gonderenlerin KENDI bildirdigi hiz ve yonden. Algilanan nesnenin hizi bu
    kayitta zaten olcum hatasi tasir; kopyalansaydi uydurma nesnede hata iki kez olurdu."""
    tr, runs = {}, []
    for r in sorted(records, key=lambda r: (r["timestep"], r["stationID"])):
        d, k = r["stationDataContainer"]["vehicleData"], r["stationID"]
        yaw, t = ego_yaw(d["heading"]), tr.get(k)
        if t is None or r["timestep"] != t[0] + 1:
            t = tr[k] = [0, []]
            runs.append(t[1])
        t[0] = r["timestep"]
        t[1].append((d["speed"] * math.cos(yaw), d["speed"] * math.sin(yaw)))
    return [x for x in runs if len(x) >= Motion.MIN_TICKS]


def _z_like(rng: random.Random, cpm: CPM) -> float:
    """Yeni uydurma iz icin yukseklik farki: mesajdaki gercek bir nesneninki (yoksa kucuk rastgele deger). Eskiden hep tam 0.0 idi."""
    zs = [o.zDistance for o in cpm.perceivedObjects if not o.isMalicious]
    return rng.choice(zs) if zs else rng.gauss(0, 0.05)


def _insert(frac: float, cpm: CPM, obj: PerceivedObject) -> None:
    """Uydurma nesne listede ize ozgu, kalici bir yere girer (eskiden hep sona; durust nesnede sira mesajdan mesaja korunur)."""
    cpm.perceivedObjects.insert(round(frac * len(cpm.perceivedObjects)), obj)


ATTACK_TYPES = [
    "ghost_vehicle",          # T1: Var olmayan arac raporla
    "position_falsification", # T2: Kendi pozisyonunu yanlis raporla
    "object_pos_falsification",# T3: Algilanan nesnenin pozisyonunu yanlis raporla
    "replay",                 # T4: Eski CPM'i tekrar gonder
    "sybil",                  # T5: Bir arac, birden fazla kimlikle
    "coordinated_fdi",        # T6: Koordineli yanlis veri enjeksiyonu
]
# K9: ayri surum olarak uretilen ek saldirilar. ATTACK_TYPES'a EKLENMEZ: inject_offline.make_plan sinif payini o listeden
# hesaplar, yayimlanan v3/v4 planlari degisirdi.
EXTRA_ATTACK_TYPES = [
    "object_removal",         # T7: gercekten algilanan nesneyi listeden sil (gizleme)
    "object_speed_inconsistent",   # T8a: nesnenin hizi sahte, konumu dogru
    "object_speed_consistent",     # T8b: hiz sahte, konum da sahte hizla ilerler
]


class AttackInjector:
    def __init__(self, attack_type: str, attacker_id: int, seed: int = 42,
                 shared_fdi_pos: Optional[tuple] = None, severity: float = 1.0, model: str = "v3"):
        assert attack_type in ATTACK_TYPES + EXTRA_ATTACK_TYPES, f"Gecersiz saldiri: {attack_type}"
        assert model in ATTACK_MODELS, f"Gecersiz saldiri modeli: {model}"
        self.model = model
        self._t2 = None                   # v4 T2 kalici iz durumu
        self._sybil_off: Dict[int, dict] = {}   # v4 T5 takma ad basina kalici ofset
        self.attack_type = attack_type
        self.attacker_id = attacker_id
        # E8 siddet carpani (1 = varsayilan): T2/T5 konum ofseti, T3 gurultu sigmasi, T4 gecikme (tik)
        self.severity = severity
        self.replay_lag = max(1, int(round(self.REPLAY_LAG_TICKS * severity)))
        self.seed = seed
        self.rng = random.Random(seed)
        self._replay_buffer: List[CPM] = []
        self._sybil_ids: List[int] = []   # fleet tarafindan (gercek istasyon kimlik araliginda) atanir
        # Sensor deneyi: takma adin ilk mesaji durust istasyonlarin ilk mesaj tikleri dagilimindan (inject_offline
        # verir). None: eski davranis (R1), takma adlar saldiriyla birlikte, isinmadan sonra dogar (ilk mesaj AUC 1.00).
        self.sybil_first_pool: Optional[List[int]] = None
        self._sybil_start: Dict[int, int] = {}
        self._ghosts: List[dict] = []
        self._fdi_id: Optional[int] = None
        self._fdi_z: Optional[float] = None
        self._fdi_track = None
        self._rm_n: Optional[int] = None         # T7: ayni anda gizlenen nesne sayisi (bir kez cekilir)
        self._rm_seen: Dict[int, int] = {}       # T7: hedef objectID -> son algilandigi tik
        self._sp_n: Optional[int] = None         # T8: ayni anda hedeflenen nesne sayisi (bir kez cekilir)
        self._sp: Dict[int, dict] = {}           # T8: algidaki objectID -> sahte hiz durumu
        self._sp_alias: Dict[int, int] = {}      # T8b: birakilan hedefin algidaki kimligi -> yayimlanan yeni kimlik
        self._sp_used: set = set()               # T8b: bu gonderenin simdiye dek gordugu ve verdigi kimlikler
        self.sensor_lib = None            # sensor_lists.SensorLibrary; None: eski kayit, davranis birebir ayni
        self._fp = None                   # sensor_lists.FakePerception (ilk mesajda)
        self._fdi_track = None
        self.fleet = None                 # AttackerFleet (T6 paylasilan iz + sybil kimlik havuzu)
        # Coordinated FDI: tum saldirganlar fleet duzeyinde ayni dunya
        # koordinatini kullanir; ego frame'e donusturulur (paylasilan ghost).
        self.shared_fdi_pos = shared_fdi_pos

    def inject(self, cpm: CPM, all_cpms: Optional[List[CPM]] = None) -> List[CPM]:
        """CPM'e saldiri enjekte eder. Liste doner (Sybil birden fazla CPM uretir)."""
        if self.sensor_lib is not None and self._fp is None:
            from sensor_lists import FakePerception
            self._fp = FakePerception(self.sensor_lib, cpm.sensors, self.seed)
        if self.attack_type == "ghost_vehicle":
            return [self._inject_ghost_sensor(cpm) if self._fp else self._inject_ghost(cpm)]
        elif self.attack_type == "position_falsification":
            return [self._falsify_own_position_v4(cpm) if self.model == "v4" else self._falsify_own_position(cpm)]
        elif self.attack_type == "object_pos_falsification":
            return [self._falsify_object_positions(cpm)]
        elif self.attack_type == "replay":
            return self._replay(cpm)
        elif self.attack_type == "sybil":
            return self._sybil(cpm)
        elif self.attack_type == "coordinated_fdi":
            return [self._coordinated_fdi(cpm, self.shared_fdi_pos)]
        elif self.attack_type == "object_removal":
            return [self._remove_objects(cpm)]
        elif self.attack_type in ("object_speed_inconsistent", "object_speed_consistent"):
            return [self._falsify_object_speed(cpm, consistent=self.attack_type.endswith("_consistent"))]
        return [cpm]

    # Sensor deneyi (S1 4.2): nokta saldirganin algilayabilecegi yerde mi. Sensorsuz kayitta eski 80 m siniri.
    def _in_view(self, x: float, y: float, cls: str = "vehicle") -> bool:
        return self._fp.covers(x, y, cls) if self._fp else math.hypot(x, y) <= SENSOR_RANGE_M

    @staticmethod
    def _ref(cpm: CPM):
        """Gonderenin yayimladigi (lat, lon, irtifa, heading): saldirganin kendi bildigi."""
        rp = cpm.managementContainer.referencePosition
        return rp.latitude, rp.longitude, rp.altitude, cpm.stationDataContainer.vehicleData.heading

    def _fabricate(self, key, ts, x, y, vX, vY, yaw, z, ref=None) -> Optional[dict]:
        """Uydurma aracin bu tikteki olcumu: liste + listeye uyan hata (sensor_model.PARAMS); bu tikte algilanmiyorsa None. (x, y) gonderen
        cercevesinde, (vX, vY) dunya hizi; yayimlanan hiz durust nesnedeki gibi dunya eksenlerinde iz suzgecinden gecer."""
        ids = self._fp.draw(key, ts, x, y, "vehicle", misses=True)
        if ids is None:
            return None
        z = self._fp.z_track(key, z, x, y, ref)       # arazi biliniyorsa oradan, yoksa izlenen durust izin degisimiyle (sabit z: o_zsd 0.60-0.68)
        dp, v = self._fp.noise(key, ts, ids, x, y, (vX, vY), yaw)
        x, y = x + float(dp[0]), y + float(dp[1])
        return dict(xDistance=round(x, 2), yDistance=round(y, 2), zDistance=z,
                    xSpeed=round(float(v[0]), 2), ySpeed=round(float(v[1]), 2),
                    detectionConfidence=_conf_for_dist(self.rng, math.hypot(x, y)), sensorIDs=ids)

    # T1, sensorlu kayit: iz ve hareket _inject_ghost ile ayni (dunya cercevesi, Motion); dogum yeri saldirganin gorus alaninda, olcum
    # _fabricate'ten. Hicbir izin algilanmadigi mesaj icerikce temizdir -> benign (T6 kurali).
    def _inject_ghost_sensor(self, cpm: CPM) -> CPM:
        cpm = copy.deepcopy(cpm)
        vd = cpm.stationDataContainer.vehicleData
        yaw = ego_yaw(vd.heading)
        c, s = math.cos(yaw), math.sin(yaw)
        ego = lambda g: (g["x"] * c + g["y"] * s, -g["x"] * s + g["y"] * c)       # noqa: E731
        used = {o.objectID for o in cpm.perceivedObjects}
        if not self._ghosts:
            self._ghosts = [{"id": None, "x": None} for _ in range(self.rng.randint(1, 3))]
        for g in self._ghosts:
            if g["x"] is not None:                                    # (x, y): gonderene gore, dunya eksenlerinde
                n = cpm.timestep - g["t"]
                vx, vy = g["m"].xy
                g["x"] += (vx - vd.speed * c) * n * TICK_S
                g["y"] += (vy - vd.speed * s) * n * TICK_S
                g["m"].step(n)
            if g["x"] is None or g["m"].done or g["id"] in used or math.hypot(g["x"], g["y"]) < 3.0 or not self._in_view(*ego(g)):
                for _ in range(1000):
                    ang, dist = self.rng.uniform(0, 2 * math.pi), self.rng.uniform(10, 60)
                    g.update(x=dist * math.cos(ang), y=dist * math.sin(ang))
                    if self._in_view(*ego(g)):
                        break
                else:
                    g["x"] = None
                    continue
                u, w = self.rng.uniform(-15, 15), self.rng.uniform(-5, 5)
                g.update(id=_free_id(self.rng, used | {h["id"] for h in self._ghosts}), z=self._fp.z(*ego(g), "vehicle"), f=self.rng.random(),
                         m=Motion(self.rng, self.fleet and self.fleet.library, (u * c - w * s, u * s + w * c)))
            g["t"] = cpm.timestep
            m = self._fabricate(g["id"], cpm.timestep, *ego(g), *g["m"].xy, yaw, g["z"], self._ref(cpm))
            if m is not None:
                _insert(g["f"], cpm, PerceivedObject(objectID=g["id"], objectClassification="vehicle", groundTruthID=None,
                                                     isMalicious=True, attackType="ghost_vehicle", **m))
                cpm.label = "ghost_vehicle"
        cpm.numberOfPerceivedObjects = len(cpm.perceivedObjects)
        return cpm

    # T1: Ghost Vehicle. Gonderenden 10-60 m'de baslayan, dunya cercevesinde MUTLAK hizli (Motion) iz; durust nesneyle ayni bicimde yayimlanir:
    # xSpeed/ySpeed mutlak hizin gonderen cercevesindeki bilesenleri, konuma cpm_encoder gurultusu (sigma = 0.1 + 0.02 d) eklenir.
    # Eskiden iz gonderen cercevesinde gurultusuz v*dt ilerliyordu: scripts/track_probe.py tek kuralla F1 1,000 (16 Ara 2026).
    # Goreli konum gonderenin bildirdigi hiz ve yonle ilerletilir (referencePosition'daki GNSS gurultusu gercek nesnede de yoktur).
    def _inject_ghost(self, cpm: CPM) -> CPM:
        cpm = copy.deepcopy(cpm)
        vd = cpm.stationDataContainer.vehicleData
        yaw = ego_yaw(vd.heading)
        c, s = math.cos(yaw), math.sin(yaw)
        if not self._ghosts:
            self._ghosts = [{"id": None, "x": None} for _ in range(self.rng.randint(1, 3))]
        for g in self._ghosts:
            if g["x"] is not None:                                    # (x, y): gonderene gore, dunya eksenlerinde
                n = cpm.timestep - g["t"]
                vx, vy = g["m"].xy
                g["x"] += (vx - vd.speed * c) * n * TICK_S
                g["y"] += (vy - vd.speed * s) * n * TICK_S
                g["m"].step(n)
            if g["x"] is None or g["m"].done or not 3.0 <= math.hypot(g["x"], g["y"]) <= SENSOR_RANGE_M:
                ang = self.rng.uniform(0, 2 * math.pi)                # menzilden cikan izin yerine yeni kimlikli yeni iz
                dist = self.rng.uniform(10, 60)
                u, w = self.rng.uniform(-15, 15), self.rng.uniform(-5, 5)
                used = {o.objectID for o in cpm.perceivedObjects} | {h["id"] for h in self._ghosts}
                g.update(id=_free_id(self.rng, used), x=dist * math.cos(ang), y=dist * math.sin(ang),
                         m=Motion(self.rng, self.fleet and self.fleet.library, (u * c - w * s, u * s + w * c)), z=_z_like(self.rng, cpm), f=self.rng.random())
            g["t"] = cpm.timestep
            vx, vy = g["m"].xy
            x, y = g["x"] * c + g["y"] * s, -g["x"] * s + g["y"] * c
            dist = math.hypot(x, y)
            sd = 0.1 + 0.02 * dist
            _insert(g["f"], cpm, PerceivedObject(
                objectID=g["id"],
                xDistance=round(x + self.rng.gauss(0, sd), 2), yDistance=round(y + self.rng.gauss(0, sd), 2), zDistance=round(g["z"], 2),
                xSpeed=round(vx * c + vy * s, 2), ySpeed=round(-vx * s + vy * c, 2),
                objectClassification="vehicle",
                detectionConfidence=_conf_for_dist(self.rng, dist),
                groundTruthID=None, isMalicious=True, attackType="ghost_vehicle",
            ))
        cpm.numberOfPerceivedObjects = len(cpm.perceivedObjects)
        cpm.label = "ghost_vehicle"
        return cpm

    # T2: Pozisyon Yaniltma
    def _falsify_own_position(self, cpm: CPM, offset_m: float = None) -> CPM:
        cpm = copy.deepcopy(cpm)
        if offset_m is None:
            offset_m = self.rng.uniform(20, 80) * self.severity
        angle = self.rng.uniform(0, 2 * math.pi)
        R = 6378137.0
        ref = cpm.managementContainer.referencePosition
        # Lat/lon ofset hesapla
        dlat = (offset_m * math.sin(angle)) / R * (180 / math.pi)
        dlon = (offset_m * math.cos(angle)) / (R * math.cos(math.radians(ref.latitude))) * (180 / math.pi)
        cpm.managementContainer.referencePosition.latitude += dlat
        cpm.managementContainer.referencePosition.longitude += dlon
        cpm.label = "position_falsification"
        return cpm

    # v4 ortak: kendi pozunu dunya cercevesinde (dE, dN) kaydir; nesneleri yeni poza gore yeniden ifade et (telafi)
    # Sensorlu kayitta sensorIDs de sahte poza uyar (S1 4.2 guncelleme): eski liste kalsaydi nesne kendi sensorunun gorus alani disinda
    # kalirdi (tek alan AUC 0.96). Sahte pozdan hicbir sensorun goremeyecegi nesne raporlanmaz. `who`: T5 takma adi.
    def _shift_pose(self, cpm: CPM, dE: float, dN: float, who=None) -> CPM:
        ref = cpm.managementContainer.referencePosition
        heading = cpm.stationDataContainer.vehicleData.heading
        lat0, lon0 = ref.latitude, ref.longitude
        e, n = latlon_to_en(lat0, lon0)
        lat1, lon1 = en_to_latlon(e + dE, n + dN)
        keep = []
        for o in cpm.perceivedObjects:
            X, Y = ego_to_world_xy(lat0, lon0, heading, o.xDistance, o.yDistance)
            x, y = world_to_ego_xy(lat1, lon1, heading, X, Y)
            if not self._in_view(x, y, o.objectClassification):    # sahte pozdan gorulemeyecek nesne raporlanmaz
                continue
            if self._fp:
                o.sensorIDs = self._fp.redraw((who, o.objectID), cpm.timestep, x, y, o.objectClassification, o.sensorIDs)
                if o.sensorIDs is None:
                    continue
            o.xDistance, o.yDistance = round(x, 2), round(y, 2)
            keep.append(o)
        cpm.perceivedObjects = keep
        cpm.numberOfPerceivedObjects = len(keep)
        ref.latitude, ref.longitude = lat1, lon1
        return cpm

    # T2 v4: puruzsuz kalici sahte iz. Ofset buyuklugu D ~ U(20, 80) x siddet ve yonu bir kez cekilir; D'ye <= RAMP_MPS hizla
    # (en az 5-15 s) dogrusal rampa ile ulasilir ("suruklenme"), sonra yon |w| <= DRIFT_RAD_S ile yavasca doner. Nesneler telafili.
    def _falsify_own_position_v4(self, cpm: CPM) -> CPM:
        cpm = copy.deepcopy(cpm)
        if self._t2 is None:
            D = self.rng.uniform(20, 80) * self.severity
            self._t2 = {"t0": cpm.timestep, "D": D, "th": self.rng.uniform(0, 2 * math.pi),
                        "w": self.rng.uniform(-DRIFT_RAD_S, DRIFT_RAD_S),
                        "ramp": max(self.rng.uniform(5.0, 15.0), D / RAMP_MPS)}
        s = self._t2
        el = (cpm.timestep - s["t0"]) * TICK_S
        mag = s["D"] * min(1.0, el / s["ramp"])
        th = s["th"] + s["w"] * el
        cpm = self._shift_pose(cpm, mag * math.cos(th), mag * math.sin(th))
        cpm.label = "position_falsification"
        return cpm

    # T3: Nesne Pozisyonu Yaniltma
    def _falsify_object_positions(self, cpm: CPM, offset_m: float = 20.0) -> CPM:
        cpm = copy.deepcopy(cpm)
        offset_m = offset_m * self.severity
        if self._fp:
            return self._falsify_object_positions_sensor(cpm, offset_m)
        for obj in cpm.perceivedObjects:
            # Sahte nokta benign nesne gibi uretilir (Y4): "gercek" konum menzil icinde olana dek ofset yeniden cekilir, sonra
            # cpm_encoder ile ayni olcum gurultusu (sigma = 0.1 + 0.02 d) eklenir. Eski kirpma sahte nesneleri tam 80 m'ye
            # yigiyordu (T3 mesajlarinin %25'i max_dist = 80.00; benign hic) ve benign gurultu kuyrugunu (>80 m) T3'ten siliyordu.
            for _ in range(1000):
                x = obj.xDistance + self.rng.gauss(0, offset_m)
                y = obj.yDistance + self.rng.gauss(0, offset_m)
                if math.hypot(x, y) <= SENSOR_RANGE_M:
                    break
            else:                                       # pratikte erisilmez: ofseti menzil icine olcekle
                d = math.hypot(x, y)
                x, y = x * SENSOR_RANGE_M * self.rng.uniform(0.5, 1.0) / d, y * SENSOR_RANGE_M * self.rng.uniform(0.5, 1.0) / d
            sd = 0.1 + 0.02 * math.hypot(x, y)
            obj.xDistance = x + self.rng.gauss(0, sd)
            obj.yDistance = y + self.rng.gauss(0, sd)
            obj.xDistance = round(obj.xDistance, 2)
            obj.yDistance = round(obj.yDistance, 2)
            obj.isMalicious = True
            obj.attackType = "object_pos_falsification"
        cpm.label = "object_pos_falsification"
        return cpm

    # T3, sensorlu kayit: ofset, nokta saldirganin gorus alanina dusene dek yeniden cekilir; liste ve hata o noktaya uyar. Konum her mesajda
    # bagimsiz sicradigindan liste de surdurulmez. Yer bulunamayan nesne degismez (pratikte yok).
    def _falsify_object_positions_sensor(self, cpm: CPM, offset_m: float) -> CPM:
        for o in cpm.perceivedObjects:
            for _ in range(1000):
                x, y = o.xDistance + self.rng.gauss(0, offset_m), o.yDistance + self.rng.gauss(0, offset_m)
                if self._in_view(x, y, o.objectClassification):
                    ids = self._fp.draw(o.objectID, cpm.timestep, x, y, o.objectClassification, persist=False)
                    if ids is not None:
                        break
            else:
                continue
            dp, _ = self._fp.noise(o.objectID, cpm.timestep, ids, x, y)
            o.xDistance, o.yDistance, o.sensorIDs = round(x + float(dp[0]), 2), round(y + float(dp[1]), 2), ids
            o.isMalicious, o.attackType, cpm.label = True, "object_pos_falsification", "object_pos_falsification"
        return cpm

    # T7: Nesne silme. Saldirgan 1-3 (x siddet) hedef secer ve algiladigi surece listesinden siler. Hedef, saldirganin kendi
    # yerel objectID'siyle izlenir (dunya gercegi kullanilmaz). REMOVAL_FORGET_TICKS boyunca algilanmayan hedef birakilir, yerine
    # o an algilananlardan yenisi secilir. Silinecek hedefin algilanmadigi mesaj degismez ve benign kalir (T6 kurali). Kalan
    # nesneler ve sirasi degismez; silinenler yalniz annotation'a yazilir (`removedObjects`).
    REMOVAL_FORGET_TICKS = 10

    def _remove_objects(self, cpm: CPM) -> CPM:
        cpm = copy.deepcopy(cpm)
        if self._rm_n is None:
            self._rm_n = max(1, int(round(self.rng.randint(1, 3) * self.severity)))
        here = [o.objectID for o in cpm.perceivedObjects]
        for oid in here:
            if oid in self._rm_seen:
                self._rm_seen[oid] = cpm.timestep
        self._rm_seen = {k: t for k, t in self._rm_seen.items() if cpm.timestep - t < self.REMOVAL_FORGET_TICKS}
        pool = [i for i in here if i not in self._rm_seen]
        for oid in self.rng.sample(pool, min(len(pool), self._rm_n - len(self._rm_seen))):
            self._rm_seen[oid] = cpm.timestep
        gone = [o for o in cpm.perceivedObjects if o.objectID in self._rm_seen]
        if not gone:
            return cpm
        cpm.perceivedObjects = [o for o in cpm.perceivedObjects if o.objectID not in self._rm_seen]
        cpm.numberOfPerceivedObjects = len(cpm.perceivedObjects)
        cpm.removedObjects = [{"objectID": o.objectID, "groundTruthID": o.groundTruthID} for o in gone]
        cpm.label = "object_removal"
        return cpm

    # T8: Nesne hizi sahteciligi (docs/S1i bolum 1). 1-3 nesnenin hizina, kendi hareket dogrultusunda, hedef basina bir kez cekilen
    # sabit bir fark (5-15 m/s x siddet) eklenir. T8a'da konum dogru kalir; T8b'de konuma sahte farkin integrali eklenir: ilk
    # mesajda 0'dan baslar, iz puruzsuz ve hizla tutarlidir. Hedef yalniz arac sinifindandir: yayaya +5 m/s eklemek sinif hizini
    # asar, saldiri tek alandan okunurdu. Azaltma yalniz nesne geri gitmeyecekse secilir. Saldirgan dunya gercegini kullanmaz.
    # SPEED_FORGET_TICKS algilanmayan ya da sahte konumu menzilden cikan hedef birakilir. T8b'de birakilan nesne gercek yerinde
    # YENI kimlikle gorunur (`aliasIDs`, yalniz annotation): ayni kimlikle onlarca metre sicramak saldiriyi ele verirdi.
    SPEED_FORGET_TICKS = 10
    SPEED_TARGET_CLASSES = ("vehicle", "motorcycle")

    def _falsify_object_speed(self, cpm: CPM, consistent: bool) -> CPM:
        cpm = copy.deepcopy(cpm)
        if self._sp_n is None:
            self._sp_n = self.rng.randint(1, 3)
        ts = cpm.timestep
        yaw = ego_yaw(cpm.stationDataContainer.vehicleData.heading)
        c, s = math.cos(yaw), math.sin(yaw)
        here = {o.objectID: o for o in cpm.perceivedObjects}
        self._sp_used.update(here)
        for k, v in self._sp_alias.items():            # sonradan gorulen gercek kimlik bir takma kimlikle cakisirsa onu degistir
            if v in here:
                self._sp_alias[k] = _free_id(self.rng, self._sp_used)
                self._sp_used.add(self._sp_alias[k])

        def release(oid):
            del self._sp[oid]
            if consistent:
                self._sp_alias[oid] = _free_id(self.rng, self._sp_used)
                self._sp_used.add(self._sp_alias[oid])

        for oid in [k for k, t in self._sp.items() if ts - t["seen"] >= self.SPEED_FORGET_TICKS]:
            release(oid)
        fresh = set()                                  # bu mesajda birakilan nesne ayni mesajda yeniden secilmez
        for oid, t in list(self._sp.items()):          # suren hedefler: ofseti ilerlet, menzili denetle
            o = here.get(oid)
            if o is None:
                continue
            self._sp_heading(t, o, c, s)
            dt = (ts - t["seen"]) * TICK_S
            t["seen"] = ts
            t["dX"] += t["dv"] * t["u"][0] * dt
            t["dY"] += t["dv"] * t["u"][1] * dt
            x, y = o.xDistance + t["dX"] * c + t["dY"] * s, o.yDistance - t["dX"] * s + t["dY"] * c
            if consistent and (not self._in_view(x, y, o.objectClassification)
                               or self._fp and not self._sp_list(t, o, ts, x, y)):
                release(oid)
                fresh.add(oid)
        pool = [k for k, o in here.items() if k not in self._sp and k not in fresh
                and o.objectClassification in self.SPEED_TARGET_CLASSES]
        for oid in self.rng.sample(pool, min(len(pool), max(0, self._sp_n - len(self._sp)))):
            o = here[oid]
            dv = self.rng.uniform(5.0, 15.0) * self.severity
            if math.hypot(o.xSpeed, o.ySpeed) >= dv and self.rng.random() < 0.5:
                dv = -dv
            t = self._sp[oid] = {"seen": ts, "t0": ts, "dv": dv, "u": None, "dX": 0.0, "dY": 0.0}
            self._sp_heading(t, o, c, s)
        hit = False
        for oid, t in self._sp.items():
            o = here.get(oid)
            if o is None:
                continue
            vx, vy = t["dv"] * t["u"][0], t["dv"] * t["u"][1]
            o.xSpeed = round(o.xSpeed + vx * c + vy * s, 2)
            o.ySpeed = round(o.ySpeed - vx * s + vy * c, 2)
            if consistent:
                x0, y0 = o.xDistance, o.yDistance
                x, y = x0 + t["dX"] * c + t["dY"] * s, y0 - t["dX"] * s + t["dY"] * c
                if t.get("ids"):
                    dp = self._fp.extra_noise((oid, t["t0"], "e"), ts, o.sensorIDs, x0, y0, t["ids"], x, y)
                    x, y = x + float(dp[0]), y + float(dp[1])
                    o.sensorIDs = t["ids"]
                o.xDistance, o.yDistance = round(x, 2), round(y, 2)
            o.isMalicious, o.attackType, hit = True, self.attack_type, True
        alias = {}
        for oid, o in here.items():
            if oid in self._sp_alias:
                o.objectID = self._sp_alias[oid]
                alias[o.objectID] = oid
        if alias:
            cpm.aliasIDs = alias
        if hit:
            cpm.label = self.attack_type
        return cpm

    def _sp_list(self, t, o, ts, x, y) -> bool:
        """T8b, sensorlu kayit: sahte konuma uyan liste (hedef donemi basina yeni iz); goremiyorsa False."""
        t["ids"] = self._fp.redraw((o.objectID, t["t0"]), ts, x, y, o.objectClassification, o.sensorIDs)
        return t["ids"] is not None

    def _sp_heading(self, t, o, c, s):
        """Hareket dogrultusu (dunya cercevesi); nesne duruyorsa son bilinen, o da yoksa rastgele bir yon."""
        v = math.hypot(o.xSpeed, o.ySpeed)
        if v > 0.5:
            t["u"] = ((o.xSpeed * c - o.ySpeed * s) / v, (o.xSpeed * s + o.ySpeed * c) / v)
        elif t["u"] is None:
            a = self.rng.uniform(0, 2 * math.pi)
            t["u"] = (math.cos(a), math.sin(a))

    # T4: Replay Saldirisi
    REPLAY_LAG_TICKS = 10  # Her zaman tam 10 tick (1s @ 10Hz) eski CPM yayinlanir

    def observe(self, cpm: CPM) -> None:
        """Saldirganin saldiri DISINDA gonderdigi durust mesaj. T4 bunlari tampona alir, boylece saldiri baslarken susmaz.
        Eskiden tampon saldiri aninda doluyordu: REPLAY_LAG_TICKS tiklik sessizlik (baska hicbir istasyonda yok) `msg_dt`
        birikimli ortalamasinda senaryo sonuna dek kaliyor ve tek basina T4'u ele veriyordu (16 Ara 2026)."""
        if self.attack_type == "replay":
            self._replay_buffer.append(copy.deepcopy(cpm))
            del self._replay_buffer[:-self.replay_lag]

    def _replay(self, cpm: CPM) -> List[CPM]:
        """Tam REPLAY_LAG_TICKS tik eski CPM'i yeni zaman damgalariyla yayinlar.
        Buffer dolana kadar (ilk LAG tik) HICBIR sey yayinlanmaz: eskiden degismemis
        mesaj 'replay' etiketiyle yayinlaniyordu."""
        self._replay_buffer.append(copy.deepcopy(cpm))
        if len(self._replay_buffer) <= self.replay_lag:
            return []
        old = copy.deepcopy(self._replay_buffer.pop(0))   # tam LAG tik once eklenen
        old.generationDeltaTime = cpm.generationDeltaTime
        if old.managementContainer is not None and cpm.managementContainer is not None:
            old.managementContainer.generationDeltaTime = cpm.managementContainer.generationDeltaTime
        old.timestep = cpm.timestep
        old.label = "replay"
        return [old]

    # T5: Sybil Saldirisi
    def _sybil(self, cpm: CPM) -> List[CPM]:
        # Saldirgan kendi true stationID'siyle de yayin yapar (paper "additional"
        # iddiasi); ek olarak 3 fake stationID ile coklu kimlik yayinlar.
        cpms = []
        own = copy.deepcopy(cpm)
        # v4 (denetim 8.4): gercek kimlik mesaji icerikce temiz -> benign; saldirganligi manifest/takma adlarin trueStationID'si
        own.label = "benign" if self.model == "v4" else "sybil"
        cpms.append(own)
        if not self._sybil_ids:
            self._sybil_ids = (self.fleet.draw_station_ids(3, self.rng) if self.fleet
                               else [_free_id(self.rng, {self.attacker_id}) for _ in range(3)])
            if self.sybil_first_pool is not None:       # takma ad gonderenden once yayin yapamaz: havuzun gonderenden sonraki kismi
                pool = [t for t in self.sybil_first_pool if t >= cpm.timestep] or [cpm.timestep]
                self._sybil_start = {i: self.rng.choice(pool) for i in self._sybil_ids}
        for sybil_id in self._sybil_ids:
            if cpm.timestep < self._sybil_start.get(sybil_id, cpm.timestep):
                continue
            fake = copy.deepcopy(cpm)
            fake.stationID = sybil_id
            fake.managementContainer.stationID = sybil_id
            if self.model == "v4":
                # kalici takma ad izi: ofset bir kez (5-30 m x siddet), yon yavasca doner; nesneler telafili
                so = self._sybil_off.get(sybil_id)
                if so is None:
                    so = self._sybil_off[sybil_id] = {"t0": cpm.timestep, "D": self.rng.uniform(5, 30) * self.severity,
                                                      "th": self.rng.uniform(0, 2 * math.pi),
                                                      "w": self.rng.uniform(-DRIFT_RAD_S, DRIFT_RAD_S)}
                th = so["th"] + so["w"] * (cpm.timestep - so["t0"]) * TICK_S
                fake = self._shift_pose(fake, so["D"] * math.cos(th), so["D"] * math.sin(th), who=sybil_id)
            else:
                # Her sybil kimlik farkli (kucuk) pozisyon ofseti
                fake = self._falsify_own_position(fake, offset_m=self.rng.uniform(5, 30) * self.severity)
            fake.label = "sybil"
            cpms.append(fake)
        return cpms

    # T6: Koordineli FDI — paylasilan DUNYA izi, her saldirgan icin ego cercevesine (heading dahil)
    # cevrilir; menzil disindaysa o mesajda enjekte edilmez. Kimlik gonderene yerel, hiz ve
    # guven benign modeline gore degisken.
    def _coordinated_fdi(self, cpm: CPM, shared_world_pos: Optional[tuple] = None) -> CPM:
        cpm = copy.deepcopy(cpm)
        ref = cpm.managementContainer.referencePosition
        heading = cpm.stationDataContainer.vehicleData.heading
        view = self._in_view if self._fp else None
        track = self.fleet.shared_track(cpm, self.rng, view) if self.fleet else None
        if track is None:
            return cpm
        X, Y, vX, vY = track.at(cpm.timestep)
        x, y = world_to_ego_xy(ref.latitude, ref.longitude, heading, X, Y)
        dist = math.hypot(x, y)
        if not self._in_view(x, y):
            # Iz hicbir saldirganin menzilinde degilse (onceki tikte de) bu saldirganin yakinina
            # yeniden demirle; aksi halde bu mesajda saldiri yok, etiket benign.
            if not self.fleet.reanchor_if_orphaned(cpm):
                return cpm
            track = self.fleet.shared_track(cpm, self.rng, view)
            X, Y, vX, vY = track.at(cpm.timestep)
            x, y = world_to_ego_xy(ref.latitude, ref.longitude, heading, X, Y)
            dist = math.hypot(x, y)
        self.fleet.mark_in_range(cpm.timestep)
        yaw = ego_yaw(heading)
        c, s_ = math.cos(yaw), math.sin(yaw)
        if self._fp:                      # liste, hata ve kacirma saldirganin kendi sensorlerinden; yeni demirlenen iz yeni kimlik alir
            if self._fdi_track is not track:
                self._fdi_track, self._fdi_id, self._fdi_z, self._fdi_f = track, None, self._fp.z(x, y, "vehicle"), self.rng.random()
            here = {o.objectID for o in cpm.perceivedObjects}
            if self._fdi_id is None or self._fdi_id in here:
                self._fdi_id = _free_id(self.rng, here)
            m = self._fabricate(track, cpm.timestep, x, y, vX, vY, yaw, self._fdi_z, self._ref(cpm))
            if m is not None:
                _insert(self._fdi_f, cpm, PerceivedObject(objectID=self._fdi_id, objectClassification="vehicle", groundTruthID=None,
                                                          isMalicious=True, attackType="coordinated_fdi", **m))
                cpm.numberOfPerceivedObjects = len(cpm.perceivedObjects)
                cpm.label = "coordinated_fdi"
            return cpm
        if self._fdi_track is not self.fleet._track:             # yeni iz: yeni kimlik, yukseklik, liste yeri
            self._fdi_track, self._fdi_z = self.fleet._track, None
            self._fdi_id = _free_id(self.rng, {o.objectID for o in cpm.perceivedObjects})
        noise = 0.1 + 0.02 * dist
        if self._fdi_z is None:
            self._fdi_z, self._fdi_f = _z_like(self.rng, cpm), self.rng.random()
        _insert(self._fdi_f, cpm, PerceivedObject(
            objectID=self._fdi_id,
            xDistance=round(x + self.rng.gauss(0, noise), 2),
            yDistance=round(y + self.rng.gauss(0, noise), 2),
            zDistance=round(self._fdi_z, 2),
            xSpeed=round(vX * c + vY * s_, 2),
            ySpeed=round(-vX * s_ + vY * c, 2),
            objectClassification="vehicle",
            detectionConfidence=_conf_for_dist(self.rng, dist),
            groundTruthID=None, isMalicious=True, attackType="coordinated_fdi",
        ))
        cpm.numberOfPerceivedObjects = len(cpm.perceivedObjects)
        cpm.label = "coordinated_fdi"
        return cpm


class SharedTrack:
    """Saldirganlarin ortak hayalet izi (ENU dunya cercevesi); hizi Motion'dan gelir, hepsi ayni durumu okur."""
    def __init__(self, X0: float, Y0: float, vX: float, vY: float, t0: int, rng: random.Random, library=None):
        self.t0, self.m = t0, Motion(rng, library, (vX, vY))
        self.s = [(X0, Y0, *self.m.xy)]

    def at(self, timestep: int):
        while len(self.s) <= timestep - self.t0:
            X, Y, vX, vY = self.s[-1]
            self.m.step()
            self.s.append((X + vX * TICK_S, Y + vY * TICK_S, *self.m.xy))
        return self.s[max(0, timestep - self.t0)]

    def over(self, timestep: int) -> bool:
        return self.m.i is not None and timestep - self.t0 >= len(self.m.seq)


def n_attackers_for(ratio: float, n_vehicles: int) -> int:
    """Saldirgan sayisi tanimi (E0c): round(oran x arac); oran 0 -> 0 (benign-only), oran>0 -> en az 1.
    Eski tanim max(1, int(...)) 8 aracta 0.1 ve 0.2'yi ayni (1) yapiyordu."""
    if ratio <= 0 or n_vehicles <= 0:
        return 0
    return min(n_vehicles, max(1, int(round(ratio * n_vehicles))))


class AttackerFleet:
    """Senaryo icerisindeki tum saldiricilari yonetir."""
    def __init__(self, attacker_ratio: float = 0.2,
                 attack_type: str = "ghost_vehicle",
                 cp_vehicle_ids: List[int] = None,
                 seed: int = 42,
                 origin_lat: float = 48.8566, origin_lon: float = 2.3522,
                 severity: float = 1.0, model: str = "v3",
                 attacker_ids: Optional[List[int]] = None, reserved_ids=()):
        """attacker_ids: saldirganlar planda sabit (sensor deneyi); yoksa tohumdan cekilir. reserved_ids: Sybil takma adi olamayacak
        kimlikler (sahnedeki oteki aktorler); verilirse takma ad araligi onlari da kapsar."""
        self.attack_type = attack_type
        self._reserved = set(reserved_ids)
        self.rng = random.Random(seed)
        self.injectors = {}
        self._track: Optional[SharedTrack] = None
        self.library: list = []      # motion_library(temiz kayitlar); inject_offline doldurur
        self._last_in_range = -10**9
        self._station_ids = list(cp_vehicle_ids or [])
        self._taken_ids: set = set()
        self.shared_fdi_pos = None   # iz ilk saldirgan mesajinda saldirganin yakinina demirlenir
        if cp_vehicle_ids:
            n_attackers = n_attackers_for(attacker_ratio, len(cp_vehicle_ids))
            if attacker_ids is None:
                attacker_ids = self.rng.sample(cp_vehicle_ids, n_attackers)
            elif len(set(attacker_ids)) != n_attackers or set(attacker_ids) - set(cp_vehicle_ids):
                raise ValueError(f"saldirgan listesi {attacker_ids}: oran {attacker_ratio} icin {n_attackers} cekirdek arac gerekir")
            for aid in attacker_ids:
                self.injectors[aid] = AttackInjector(
                    attack_type, aid, seed=seed + aid, severity=severity, model=model,
                )
                self.injectors[aid].fleet = self

    def draw_station_ids(self, k: int, rng: random.Random) -> List[int]:
        """Sybil kimlikleri: gercek istasyon kimlik araliginda, cakismasiz (attacker_id+1000 izi yok)."""
        lo, hi = (min(self._station_ids), max(self._station_ids)) if self._station_ids else (1, ID_MAX)
        # Filo duzeyinde: birden cok Sybil saldirganinin takma adlari da birbirine cakismasin
        taken = self._taken_ids
        taken.update(self._station_ids)
        if self._reserved:
            taken.update(self._reserved)
            lo, hi = min(taken | {lo}), max(self._reserved | {hi}) + 50
        out = []
        while len(out) < k:
            i = rng.randint(lo, max(hi, lo + 50))
            if i not in taken:
                taken.add(i)
                out.append(i)
        return out

    def mark_in_range(self, timestep: int):
        self._last_in_range = max(self._last_in_range, timestep)

    def reanchor_if_orphaned(self, cpm: CPM) -> bool:
        if cpm.timestep - self._last_in_range > 1:
            self._track = None
            return True
        return False

    def shared_track(self, cpm: CPM, rng: random.Random, view=None) -> SharedTrack:
        """view(x, y): demirleyen saldirganin gorus alani (sensorlu kayit); iz onun icinde dogar."""
        if self._track is None or self._track.over(cpm.timestep):
            ref = cpm.managementContainer.referencePosition
            e, n = latlon_to_en(ref.latitude, ref.longitude)
            ang = self.rng.uniform(0, 2 * math.pi)
            d = self.rng.uniform(15.0, 60.0)
            if view is not None:
                heading = cpm.stationDataContainer.vehicleData.heading
                for _ in range(1000):
                    if view(*world_to_ego_xy(ref.latitude, ref.longitude, heading, e + d * math.cos(ang), n + d * math.sin(ang))):
                        break
                    ang, d = self.rng.uniform(0, 2 * math.pi), self.rng.uniform(15.0, 60.0)
            sp = self.rng.uniform(0.0, 12.0)
            hd = self.rng.uniform(0, 2 * math.pi)
            self._track = SharedTrack(e + d * math.cos(ang), n + d * math.sin(ang),
                                      sp * math.cos(hd), sp * math.sin(hd), cpm.timestep, self.rng, self.library)
        return self._track

    def is_attacker(self, vehicle_id: int) -> bool:
        return vehicle_id in self.injectors

    def inject(self, vehicle_id: int, cpm: CPM, all_cpms: List[CPM] = None) -> List[CPM]:
        if vehicle_id not in self.injectors:
            return [cpm]
        return self.injectors[vehicle_id].inject(cpm, all_cpms)
