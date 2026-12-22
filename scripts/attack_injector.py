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
# R1 deney 3 (docs/R1_fren_uyum.md, on kayitli): uyum saglayan saldirgan, YALNIZ test verisi. Varsayilan kapali (bos kume) = R1 ile bayt
# bayt ayni cikti (tests/test_uyum.py). A1: T1/T6 uydurma iz gonderenin menzil kenarinda (70-80 m) dogar ve iceri dogru ilerler (10-60 m'de
# ani belirme yok); A2: T3 ofseti nesne basina bir kez (dunya cercevesinde), buyuklugu durust tutarlilik artiginin %95'ligiyle sinirli;
# A3: T5 takma adin ilk mesaji durust istasyonlarin ilk mesaj tikleri dagilimindan (cpmbench_sensor d0b9f83 ile ayni tanim).
ADAPTIVE = ("A1", "A2", "A3")
A1_DIST = (70.0, 80.0)    # dogma uzakligi (m)
A1_AIM = math.pi / 6      # iceri yon: gonderene dogru +- 30 derece
# A1' (docs/R1_fren_uyum.md duzeltme 3, sizinti kapisindan ONCE): a1_pool verilirse dogma uzakligi 70-80 m yerine durust nesnelerin ilk
# gorunme uzakligi dagilimindan (mk_uyum.py ilk; benign_only, istasyonun ilk mesajinda olmayan nesneler) cekilir, [3, 80] m'ye kirpilir.
# Guven zaten durust modelden o uzaklikta (_conf_for_dist). T6'da her gonderen iz basina bir esik cekip izi ilk kez esigin icinde raporlar
# (izi demirleyen gonderen hemen). a1_pool yoksa A1 eski haliyle (durdurulan kosu yeniden uretilebilir).


def _a1_dist(rng: random.Random, pool) -> float:
    if pool:
        return min(SENSOR_RANGE_M, max(3.0, rng.choice(pool)))
    return rng.uniform(*A1_DIST)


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

    def __init__(self, rng: random.Random, library, fallback, aim: Optional[float] = None):
        """aim (A1): kopyalanan dizinin ilk hizi bu dunya yonune dondurulur (dizi duruyorsa rastgele aci kalir)."""
        self.seq, self.i = [fallback], None
        if library:
            run = rng.choice(library)
            self.i = rng.randint(0, len(run) - self.MIN_TICKS)
            th = rng.uniform(0, 2 * math.pi)
            if aim is not None and math.hypot(*run[self.i]) > 0.5:
                th = aim - math.atan2(run[self.i][1], run[self.i][0])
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
]


class AttackInjector:
    def __init__(self, attack_type: str, attacker_id: int, seed: int = 42,
                 shared_fdi_pos: Optional[tuple] = None, severity: float = 1.0, model: str = "v3",
                 adaptive=(), a2_bound: Optional[float] = None, a1_pool=None):
        assert attack_type in ATTACK_TYPES + EXTRA_ATTACK_TYPES, f"Gecersiz saldiri: {attack_type}"
        assert model in ATTACK_MODELS, f"Gecersiz saldiri modeli: {model}"
        self.adaptive = frozenset(adaptive or ())
        assert self.adaptive <= set(ADAPTIVE), f"Gecersiz uyum: {self.adaptive}"
        assert "A2" not in self.adaptive or (a2_bound is not None and a2_bound > 0), "A2 icin a2_bound gerekli"
        self.a2_bound = a2_bound
        self.a1_pool = tuple(a1_pool) if a1_pool else None      # A1' (None = A1)
        self._fdi_thr = (None, None)                             # A1' T6: (iz, bu gonderenin ilk raporlama esigi)
        self._t3_off: Dict[int, tuple] = {}     # A2: nesne kimligi -> dunya cercevesinde kalici ofset
        # A3: takma adin ilk mesaji icin durust ilk mesaj tikleri (inject_offline verir); None = R1 davranisi
        self.sybil_first_pool: Optional[List[int]] = None
        self._sybil_start: Dict[int, int] = {}
        self.model = model
        self._t2 = None                   # v4 T2 kalici iz durumu
        self._sybil_off: Dict[int, dict] = {}   # v4 T5 takma ad basina kalici ofset
        self.attack_type = attack_type
        self.attacker_id = attacker_id
        # E8 siddet carpani (1 = varsayilan): T2/T5 konum ofseti, T3 gurultu sigmasi, T4 gecikme (tik)
        self.severity = severity
        self.replay_lag = max(1, int(round(self.REPLAY_LAG_TICKS * severity)))
        self.rng = random.Random(seed)
        self._replay_buffer: List[CPM] = []
        self._sybil_ids: List[int] = []   # fleet tarafindan (gercek istasyon kimlik araliginda) atanir
        self._ghosts: List[dict] = []
        self._fdi_id: Optional[int] = None
        self._fdi_z: Optional[float] = None
        self._fdi_track = None
        self._fdi_acq = None              # A1: bu gonderenin kenardan aldigi ortak iz
        self._rm_n: Optional[int] = None         # T7: ayni anda gizlenen nesne sayisi (bir kez cekilir)
        self._rm_seen: Dict[int, int] = {}       # T7: hedef objectID -> son algilandigi tik
        self.fleet = None                 # AttackerFleet (T6 paylasilan iz + sybil kimlik havuzu)
        # Coordinated FDI: tum saldirganlar fleet duzeyinde ayni dunya
        # koordinatini kullanir; ego frame'e donusturulur (paylasilan ghost).
        self.shared_fdi_pos = shared_fdi_pos

    def inject(self, cpm: CPM, all_cpms: Optional[List[CPM]] = None) -> List[CPM]:
        """CPM'e saldiri enjekte eder. Liste doner (Sybil birden fazla CPM uretir)."""
        if self.attack_type == "ghost_vehicle":
            return [self._inject_ghost(cpm)]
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
        return [cpm]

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
                dist = _a1_dist(self.rng, self.a1_pool) if "A1" in self.adaptive else self.rng.uniform(10, 60)
                u, w = self.rng.uniform(-15, 15), self.rng.uniform(-5, 5)
                used = {o.objectID for o in cpm.perceivedObjects} | {h["id"] for h in self._ghosts}
                fb, aim = (u * c - w * s, u * s + w * c), None
                if "A1" in self.adaptive:                             # iceri: gonderene dogru (dunya ekseninde -ang) +- A1_AIM
                    aim = ang + math.pi + self.rng.uniform(-A1_AIM, A1_AIM)
                    fb = (math.hypot(u, w) * math.cos(aim), math.hypot(u, w) * math.sin(aim))
                g.update(id=_free_id(self.rng, used), x=dist * math.cos(ang), y=dist * math.sin(ang),
                         m=Motion(self.rng, self.fleet and self.fleet.library, fb, aim), z=_z_like(self.rng, cpm), f=self.rng.random())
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
    @staticmethod
    def _shift_pose(cpm: CPM, dE: float, dN: float) -> CPM:
        ref = cpm.managementContainer.referencePosition
        heading = cpm.stationDataContainer.vehicleData.heading
        lat0, lon0 = ref.latitude, ref.longitude
        e, n = latlon_to_en(lat0, lon0)
        lat1, lon1 = en_to_latlon(e + dE, n + dN)
        keep = []
        for o in cpm.perceivedObjects:
            X, Y = ego_to_world_xy(lat0, lon0, heading, o.xDistance, o.yDistance)
            x, y = world_to_ego_xy(lat1, lon1, heading, X, Y)
            if math.hypot(x, y) > SENSOR_RANGE_M:          # sahte pozdan gorulemeyecek nesne raporlanmaz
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
        if "A2" in self.adaptive:
            return self._falsify_object_positions_a2(cpm, offset_m)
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

    # A2 (uyum, yalniz test): ofset nesne basina BIR KEZ cekilir (eksen basina N(0, offset_m), R1 ile ayni dagilim), buyuklugu a2_bound'a
    # (durust tutarlilik artiginin %95'ligi) kirpilir ve dunya cercevesinde iz boyunca sabit kalir; her mesajda gonderen cercevesine
    # cevrilir. Olcum gurultusu R1'deki gibi (sigma = 0.1 + 0.02 d). Kucuk ofsetle menzil disina tasma pratikte yok; ret dongusu yok.
    def _falsify_object_positions_a2(self, cpm: CPM, offset_m: float) -> CPM:
        yaw = ego_yaw(cpm.stationDataContainer.vehicleData.heading)
        c, s = math.cos(yaw), math.sin(yaw)
        for obj in cpm.perceivedObjects:
            off = self._t3_off.get(obj.objectID)
            if off is None:
                gx, gy = self.rng.gauss(0, offset_m), self.rng.gauss(0, offset_m)
                m = math.hypot(gx, gy)
                if m > self.a2_bound:
                    gx, gy = gx * self.a2_bound / m, gy * self.a2_bound / m
                off = self._t3_off[obj.objectID] = (gx, gy)
            x = obj.xDistance + off[0] * c + off[1] * s
            y = obj.yDistance - off[0] * s + off[1] * c
            sd = 0.1 + 0.02 * math.hypot(x, y)
            obj.xDistance = round(x + self.rng.gauss(0, sd), 2)
            obj.yDistance = round(y + self.rng.gauss(0, sd), 2)
            obj.isMalicious = True
            obj.attackType = "object_pos_falsification"
        cpm.label = "object_pos_falsification"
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
            if self.sybil_first_pool is not None:       # A3 (d0b9f83): takma ad gonderenden once yayin yapamaz: havuzun sonraki kismi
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
                fake = self._shift_pose(fake, so["D"] * math.cos(th), so["D"] * math.sin(th))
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
        before = self.fleet._track if self.fleet else None
        track = self.fleet.shared_track(cpm, self.rng) if self.fleet else None
        if track is None:
            return cpm
        X, Y, vX, vY = track.at(cpm.timestep)
        x, y = world_to_ego_xy(ref.latitude, ref.longitude, heading, X, Y)
        dist = math.hypot(x, y)
        if dist > SENSOR_RANGE_M:
            # Iz hicbir saldirganin menzilinde degilse (onceki tikte de) bu saldirganin yakinina
            # yeniden demirle; aksi halde bu mesajda saldiri yok, etiket benign.
            if not self.fleet.reanchor_if_orphaned(cpm):
                return cpm
            X, Y, vX, vY = self.fleet.shared_track(cpm, self.rng).at(cpm.timestep)
            x, y = world_to_ego_xy(ref.latitude, ref.longitude, heading, X, Y)
            dist = math.hypot(x, y)
        if "A1" in self.adaptive and self._fdi_acq is not self.fleet._track:
            # A1: gonderen izi ancak menzil kenarindan (>= 70 m) girerken alir; izin dogdugu anda menzilin icindeyse raporlamaz
            # (ani belirme yok). Alinan iz menzilden cikip donerse kenardan doner.
            if self.a1_pool is None:
                if dist < A1_DIST[0]:
                    return cpm
            else:                                                 # A1': gonderen basina esik; izi bu cagrida demirleyen hemen raporlar
                if self._fdi_thr[0] is not self.fleet._track:
                    thr = math.inf if self.fleet._track is not before else _a1_dist(self.rng, self.a1_pool)
                    self._fdi_thr = (self.fleet._track, thr)
                if dist > self._fdi_thr[1]:
                    return cpm
            self._fdi_acq = self.fleet._track
        self.fleet.mark_in_range(cpm.timestep)
        yaw = ego_yaw(heading)
        c, s_ = math.cos(yaw), math.sin(yaw)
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
    def __init__(self, X0: float, Y0: float, vX: float, vY: float, t0: int, rng: random.Random, library=None, aim=None):
        self.t0, self.m = t0, Motion(rng, library, (vX, vY), aim)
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
                 severity: float = 1.0, model: str = "v3", adaptive=(), a2_bound: Optional[float] = None, a1_pool=None):
        self.attack_type = attack_type
        self.adaptive = frozenset(adaptive or ())
        self.a1_pool = tuple(a1_pool) if a1_pool else None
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
            attacker_ids = self.rng.sample(cp_vehicle_ids, n_attackers)
            for aid in attacker_ids:
                self.injectors[aid] = AttackInjector(
                    attack_type, aid, seed=seed + aid, severity=severity, model=model, adaptive=adaptive, a2_bound=a2_bound,
                    a1_pool=a1_pool,
                )
                self.injectors[aid].fleet = self

    def draw_station_ids(self, k: int, rng: random.Random) -> List[int]:
        """Sybil kimlikleri: gercek istasyon kimlik araliginda, cakismasiz (attacker_id+1000 izi yok)."""
        lo, hi = (min(self._station_ids), max(self._station_ids)) if self._station_ids else (1, ID_MAX)
        # Filo duzeyinde: birden cok Sybil saldirganinin takma adlari da birbirine cakismasin
        taken = self._taken_ids
        taken.update(self._station_ids)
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

    def shared_track(self, cpm: CPM, rng: random.Random) -> SharedTrack:
        if self._track is None or self._track.over(cpm.timestep):
            ref = cpm.managementContainer.referencePosition
            e, n = latlon_to_en(ref.latitude, ref.longitude)
            ang = self.rng.uniform(0, 2 * math.pi)
            d = _a1_dist(self.rng, self.a1_pool) if "A1" in self.adaptive else self.rng.uniform(15.0, 60.0)
            sp = self.rng.uniform(0.0, 12.0)
            hd = self.rng.uniform(0, 2 * math.pi)
            aim = None
            if "A1" in self.adaptive:                     # menzil kenarindan demirleyen saldirgana dogru +- A1_AIM
                hd = aim = ang + math.pi + self.rng.uniform(-A1_AIM, A1_AIM)
            self._track = SharedTrack(e + d * math.cos(ang), n + d * math.sin(ang),
                                      sp * math.cos(hd), sp * math.sin(hd), cpm.timestep, self.rng, self.library, aim)
        return self._track

    def is_attacker(self, vehicle_id: int) -> bool:
        return vehicle_id in self.injectors

    def inject(self, vehicle_id: int, cpm: CPM, all_cpms: List[CPM] = None) -> List[CPM]:
        if vehicle_id not in self.injectors:
            return [cpm]
        return self.injectors[vehicle_id].inject(cpm, all_cpms)
