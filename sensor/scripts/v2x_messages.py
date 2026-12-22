"""
CAM, VAM ve BSM uretimi (docs/S1f bolum 1, 4, 5; docs/S4_cam_vam_bsm.md). CARLA ve GPU gerekmez; sahne + YOGUN (ETSI kuralindan gecmemis) enjeksiyon
akisindan calisir. sensor_pipeline.py build cagirir: D/v2x/{cam,vam,bsm}/<sid>.jsonl.xz + .ann.jsonl.xz

K13: gonderenin KENDI durumu (konum, yukseklik, hiz, yon, boyuna ivme, boy, en) o tikteki CPM'de ne ise CAM ve BSM'de odur; ayri gurultu cekilmez.
CAM tetigi bildirilen duruma gore calisir. CPM'de olmayan alanlar (yaw hizi, pedal, isik, vites) sahneden, T4'te ayni gecikmeyle okunur.
Her takma ad (T5) kendi CAM ve BSM'ini yollar. Cihazli motosiklet CAM + BSM, cihazli yaya ve bisikletli VAM yollar; hepsi durust.

Isaretler: yayimlanan dunya (ENU, heading = 90 - CARLA yaw) CARLA'nin ayna goruntusudur. Bu yuzden CARLA'da saga donus burada sola donustur:
yaw hizi, yanal ivme, direksiyon ve sinyal yonu yayimlanan heading ile tutarli olacak bicimde yazilir.
"""
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sensor_model import PARAMS, _rng, ar1, ego_states, carla_heading_to_etsi, carla_to_wgs84   # noqa: E402
from world_frame import latlon_to_en                                                          # noqa: E402

KINDS = ("cam", "vam", "bsm")
SELF_ATTACKS = ("position_falsification", "replay", "sybil")    # gonderenin kendi durumunu degistirenler; otekilerde CAM/BSM durusttur
V2X = {
    "equipped": 0.5,             # cihazli yaya / bisikletli / motosikletli payi: VARSAYIM
    "vam_pos_rmse": 7.0,         # m, yatay; S1f bolum 3: VARSAYIM
    "vam_pos_tau": 60.0,         # s, konum hatasinin iliski suresi: VARSAYIM
    "steer_deg": 70.0, "steer_ratio": 15.0,     # CARLA steer [-1, 1] -> teker acisi -> direksiyon: VARSAYIM
}
# tik = 0.1 s. CAM: EN 302 637-2 V1.4.1 md. 6.1.3; VAM: TS 103 300-3 V2.2.1 md. 6.2, 6.4.1 ve Tablo 16-17
D_POS, D_SPEED, D_HEAD, HEAD_MIN = 4.0, 0.5, 4.0, 0.5           # HEAD_MIN (m/s): yavas yayada hiz yonu tanimsiz (bizim secimimiz, realism_layers gibi)
CAM_MAX, CAM_N, CAM_LF = 10, 3, 5
VAM_MAX, VAM_LF = 50, 20
ACC_CLIP = 20.0
LIGHTS = (("lowBeam", 2), ("highBeam", 4), ("leftTurnSignal", 16), ("rightTurnSignal", 32), ("reverseLight", 64), ("fogLight", 128), ("parkingLights", 1))
TRUCKS, BUSES, VANS = ("firetruck", "carlacola"), ("fusorosa",), ("ambulance", "sprinter")


def _angle(a, b):
    return abs((a - b + 180) % 360 - 180)


class _Trigger:
    """Son gonderilen duruma gore degisim kosullari (CAM ve VAM ortak)."""
    last = None

    def moved(self, s, head_min=0.0):
        p = self.last
        return (math.hypot(s[1] - p[1], s[2] - p[2]) > D_POS or abs(s[3] - p[3]) > D_SPEED
                or (min(s[3], p[3]) >= head_min and _angle(s[4], p[4]) > D_HEAD))


class CamTrigger(_Trigger):
    """step(ts, dogu, kuzey, hiz, heading) -> None | "hf" | "lf" (dusuk frekans kabi da var). DCC siniri yok (T_GenCam_Dcc = 100 ms)."""

    def __init__(self):
        self.t_gen, self.n, self.lf = CAM_MAX, 0, None

    def step(self, *s):
        if self.last is not None:
            gap = s[0] - self.last[0]
            if self.moved(s):
                self.t_gen, self.n = min(gap, CAM_MAX), 0
            elif gap >= self.t_gen:
                self.n += 1
                if self.n >= CAM_N:
                    self.t_gen = CAM_MAX
            else:
                return None
        self.last = s
        if self.lf is None or s[0] - self.lf >= CAM_LF:
            self.lf = s[0]
            return "lf"
        return "hf"


class VamTrigger(_Trigger):
    def __init__(self):
        self.lf = None

    def step(self, *s):
        if self.last is not None and s[0] - self.last[0] < VAM_MAX and not self.moved(s, HEAD_MIN):
            return None
        self.last = s
        if self.lf is None or s[0] - self.lf >= VAM_LF:
            self.lf = s[0]
            return "lf"
        return "hf"


def equipped(sc, seed, share=V2X["equipped"]):
    """Cihazli VRU'larin aktor siralari. Pay tam sayi cikmazsa asagi/yukari yuvarlama senaryo numarasina gore donusumlu (3'te 1 ve 2)."""
    sid, out = sc.head["scenario_id"], []
    odd = int("".join(c for c in sid if c.isdigit()) or 0) % 2
    for kind in ("pedestrian", "bicycle", "motorcycle"):
        k = [i for i, a in enumerate(sc.actors) if a["kind"] == kind]
        n = len(k) * share
        n = math.ceil(n) if odd else math.floor(n)
        out += sorted(_rng(seed, sid, "cihaz", kind).choice(k, n, replace=False).tolist()) if n else []
    return out


class Motion:
    """CPM'de olmayan, sahneden okunan durum: aktor ve tik sirasina gore."""

    def __init__(self, sc):
        self.sc, p = sc, sc.pose
        y, dv = np.radians(p[:, :, 5]), np.full(p[:, :, 6:9].shape, 0.0)
        dt = np.diff(np.array(sc.ticks, float))[:, None, None] * sc.head.get("dt", 0.1)
        dv[1:] = np.nan_to_num(np.diff(p[:, :, 6:9], axis=0) / dt)
        dv[np.abs(dv) > ACC_CLIP] = 0.0                          # boyuna ivmeyle ayni kirpma (isinlanma sicramasi)
        self.lat, self.vert, self.yaw = -dv[:, :, 0] * np.sin(y) + dv[:, :, 1] * np.cos(y), dv[:, :, 2], p[:, :, 11]
        self.col = {i: k for k, i in enumerate(sc.ids)}
        self.row = {t: i for i, t in enumerate(sc.ticks)}

    def at(self, actor_id, tick):
        """(yanal ivme, dusey ivme, yaw hizi, pedal/isik satiri ya da None); yanal ve yaw sola pozitif (ETSI)."""
        i, k = self.row[tick], self.col[actor_id]
        return (*(round(float(x[i, k]), 3) + 0.0 for x in (self.lat, self.vert, self.yaw)), self.sc.control[i].get(actor_id))


def own_states(recs, true_ids):
    """Yogun akis -> [(tik, istasyon, gercek istasyon, konum, aracVerisi, etiket, kaynak tik)]. Kaynak tik: T4'te gonderilen durumun alindigi an."""
    from attack_injector import AttackInjector
    lag, out = AttackInjector.REPLAY_LAG_TICKS, []
    for r, t in zip(recs, true_ids):
        st, ts = r["stationID"], r["timestep"]
        lab = r["label"] if r["label"] in SELF_ATTACKS and (r["label"] != "sybil" or st != t) else "benign"
        out.append((ts, st, t, r["managementContainer"]["referencePosition"], r["stationDataContainer"]["vehicleData"], lab,
                    ts - lag if lab == "replay" else ts))
    return out


def motorcycle_states(sc, seed, who, P=PARAMS):
    """Cihazli motosikletler: CPM gonderenle ayni kendi-durum modeli (GNSS hatasi dahil)."""
    out = []
    for k in who:
        if sc.actors[k]["kind"] != "motorcycle":
            continue
        gnss = _rng(seed, sc.head["scenario_id"], sc.ids[k], "gnss").normal(0, P["gnss_sd"], (len(sc.ticks), 2))
        out += [(t, sc.ids[k], sc.ids[k], *e, "benign", t) for t, e in zip(sc.ticks, ego_states(sc, k, gnss)) if e is not None]
    return out


def _station_type(a):
    """ETSI StationType: 4 motosiklet, 5 otomobil, 6 otobus, 7 hafif, 8 agir ticari."""
    t = a["type_id"]
    return 4 if a["kind"] == "motorcycle" else 8 if any(x in t for x in TRUCKS) else 6 if any(x in t for x in BUSES) else 7 if any(x in t for x in VANS) else 5


def _head(mid, st, ts, sid):
    return {"protocolVersion": 2, "messageID": mid, "stationID": st, "generationDeltaTime": int(ts * 100) % 65536, "timestep": ts, "scenarioID": sid}


def _ann(s):
    return {"timestep": s[0], "stationID": s[1], "label": s[5], "trueStationID": s[2]}


def _by_station(states):
    d = defaultdict(list)
    for s in states:
        d[s[1]].append(s)
    return [sorted(d[k], key=lambda s: s[0]) for k in sorted(d)]


def _ordered(rows):
    return sorted(rows, key=lambda x: (x[1]["timestep"], x[1]["stationID"]))


def cams(sc, states, motion=None):
    """[(yayimlanan CAM, annotation)]. Yol gecmisi yazilmaz (standartta 0 nokta olabilir; alici onceki CAM'lerden kurar)."""
    mo, sid, out = motion or Motion(sc), sc.head["scenario_id"], []
    for ss in _by_station(states):
        trig = CamTrigger()
        for s in ss:
            ts, st, true, rp, vd, _, src = s
            kind = trig.step(ts, *latlon_to_en(rp["latitude"], rp["longitude"]), vd["speed"], vd["heading"])
            if kind is None:
                continue
            lat, vert, yaw, c = mo.at(true, src)
            hf = {"heading": vd["heading"], "speed": vd["speed"], "driveDirection": "backward" if c and c[5] else "forward",
                  "vehicleLength": vd["length"], "vehicleWidth": vd["width"], "longitudinalAcceleration": vd["acceleration"],
                  "lateralAcceleration": lat, "verticalAcceleration": vert, "yawRate": yaw,
                  "curvature": round(math.radians(yaw) / vd["speed"], 5) + 0.0 if vd["speed"] >= 1 else None,
                  "accelerationControl": {"brakePedalEngaged": c[1] > 0 or bool(c[2]), "gasPedalEngaged": c[0] > 0} if c else None}
            m = dict(_head(2, st, ts, sid), stationType=_station_type(sc.actors[mo.col[true]]), referencePosition=rp, highFrequency=hf)
            if kind == "lf":
                m["lowFrequency"] = {"vehicleRole": "default", "exteriorLights": [n for n, b in LIGHTS if c[6] & b] if c else None}
            out.append((m, _ann(s)))
    return _ordered(out)


def bsms(sc, states, seed, motion=None, P=PARAMS):
    """[(BSM cekirdegi, annotation)], her tikte (10 Hz). Istasyon kimligi yalniz annotation'da; `id` ve `msgCnt` her kimlik icin bagimsiz baslar.
    CARLA'da karsiligi olmayan fren alanlari "unavailable". Birimler fiziksel (m, m/s, derece), J2735 tam sayilari degil."""
    mo, sid, out = motion or Motion(sc), sc.head["scenario_id"], []
    na = "unavailable"
    for ss in _by_station(states):
        r = _rng(seed, sid, ss[0][1], "bsm")
        tid, cnt = bytes(r.integers(0, 256, 4, dtype=np.uint8)).hex(), int(r.integers(128))
        for n, s in enumerate(ss):
            ts, st, true, rp, vd, _, src = s
            lat, vert, yaw, c = mo.at(true, src)
            steer = None if c is None else round(min(max(-c[3] * V2X["steer_deg"] * V2X["steer_ratio"], -189.0), 189.0), 1) + 0.0
            out.append(({
                "messageID": 20, "timestep": ts, "scenarioID": sid, "msgCnt": (cnt + n) % 128, "id": tid, "secMark": ts * 100 % 60000,
                "lat": rp["latitude"], "long": rp["longitude"], "elev": rp["altitude"], "accuracy": {"semiMajor": P["gnss_sd"], "semiMinor": P["gnss_sd"]},
                "transmission": na if c is None else "reverseGears" if c[5] else "forwardGears" if c[4] > 0 else "neutral",
                "speed": vd["speed"], "heading": vd["heading"], "angle": steer,
                "accelSet": {"long": vd["acceleration"], "lat": -lat + 0.0, "vert": vert, "yaw": -yaw + 0.0},          # J2735: saga pozitif
                "brakes": {"wheelBrakes": na if c is None else ["leftFront", "leftRear", "rightFront", "rightRear"] if c[1] > 0 or c[2] else [],
                           "traction": na, "abs": na, "scs": na, "brakeBoost": na, "auxBrakes": na},
                "size": {"width": vd["width"], "length": vd["length"]}}, _ann(s)))
    return _ordered(out)


def vams(sc, seed, who, V=V2X):
    """[(VAM, annotation)]: cihazli yaya (profil 1) ve bisikletli (profil 2). Konumda zamanda iliskili telefon hatasi; hiz ve yon gercektir (sinir).
    Kume, guzergah kesisimi ve tekrar azaltma (md. 6.4.3) yok."""
    sid, out, T = sc.head["scenario_id"], [], len(sc.ticks)
    sd, rho = V["vam_pos_rmse"] / math.sqrt(2), math.exp(-sc.head.get("dt", 0.1) / V["vam_pos_tau"])
    for k in who:
        kind = sc.actors[k]["kind"]
        if kind == "motorcycle":
            continue
        st, p, trig = sc.ids[k], sc.pose[:, k], VamTrigger()
        err = ar1(_rng(seed, sid, st, "telefon").standard_normal((T, 2)), rho) * sd
        for i, ts in enumerate(sc.ticks):
            if np.isnan(p[i, 0]):
                continue
            v = float(np.hypot(p[i, 6], p[i, 7]))
            yaw = math.degrees(math.atan2(p[i, 7], p[i, 6])) if v >= HEAD_MIN else p[i, 5]
            head, speed = round(float(carla_heading_to_etsi(yaw)), 1), round(v, 2)
            x, y = p[i, 0] + err[i, 0], p[i, 1] + err[i, 1]
            how = trig.step(ts, x, y, speed, head)
            if how is None:
                continue
            lat, lon, alt = carla_to_wgs84(x, y, p[i, 2])
            m = dict(_head(16, st, ts, sid), stationType=1 if kind == "pedestrian" else 2,
                     referencePosition={"latitude": float(lat), "longitude": float(lon), "altitude": float(alt)},
                     highFrequency={"heading": head, "speed": speed})
            if how == "lf":
                m["lowFrequency"] = {"profile": 1 if kind == "pedestrian" else 2}
            out.append((m, {"timestep": ts, "stationID": st, "label": "benign", "trueStationID": st}))
    return _ordered(out)


def messages(sc, states, seed):
    """states: own_states ciktisi (butun istasyonlar). {"cam"|"vam"|"bsm": [(mesaj, annotation)]}"""
    who, mo = equipped(sc, seed), Motion(sc)
    states = states + motorcycle_states(sc, seed, who)
    return {"cam": cams(sc, states, mo), "vam": vams(sc, seed, who), "bsm": bsms(sc, states, seed, mo)}


def write(out, sid, msgs, preset=6):
    """D/v2x altina yazar; yazilan yollar doner."""
    from annotations import ann_path
    from sensor_scene import write_jsonl_xz
    paths = []
    for kind, rows in msgs.items():
        p = Path(out) / kind / f"{sid}.jsonl.xz"
        write_jsonl_xz(p, (m for m, _ in rows), preset)
        write_jsonl_xz(ann_path(p), (a for _, a in rows), preset)
        paths += [p, ann_path(p)]
    return paths


class CamCheck:
    """Sizinti kapisi (S1f bolum 5): CPM mesaji basina, ayni istasyonun o ana dek aldigi CAM'lerle (ve o tikteki BSM ile) fark alanlari."""

    def __init__(self, root, sid, bsm=True):
        from annotations import ann_path, iter_public
        read = lambda k: zip(iter_public(Path(root) / k / f"{sid}.jsonl.xz"), iter_public(ann_path(Path(root) / k / f"{sid}.jsonl.xz")))    # noqa: E731
        self.cam, self.bsm, self.pos = defaultdict(list), {}, defaultdict(int)
        for m, a in read("cam"):
            self.cam[a["stationID"]].append((m["timestep"], m["referencePosition"], m["highFrequency"]))
        if bsm:
            for m, a in read("bsm"):
                self.bsm[(a["timestep"], a["stationID"])] = ({"latitude": m["lat"], "longitude": m["long"]}, m)

    @staticmethod
    def _diff(r, rp, v, dt, pre):
        q, w = r["managementContainer"]["referencePosition"], r["stationDataContainer"]["vehicleData"]
        (x, y), (X, Y) = latlon_to_en(rp["latitude"], rp["longitude"]), latlon_to_en(q["latitude"], q["longitude"])
        h = math.radians(v["heading"])
        return {f"{pre}_dpos": math.hypot(X - x, Y - y), f"{pre}_dpos_pred": math.hypot(X - x - v["speed"] * math.sin(h) * dt, Y - y - v["speed"] * math.cos(h) * dt),
                f"{pre}_dspeed": abs(w["speed"] - v["speed"]), f"{pre}_dheading": _angle(w["heading"], v["heading"])}

    def fields(self, r):
        """Kayitlar istasyon basina zaman sirasinda verilmeli."""
        st, ts = r["stationID"], r["timestep"]
        c = self.cam.get(st, [])
        i = self.pos[st]
        while i < len(c) and c[i][0] <= ts:
            i += 1
        self.pos[st] = i
        f = {"cam_missing": float(i == 0), "bsm_missing": float((ts, st) not in self.bsm)}
        if i:
            t, rp, v = c[i - 1]
            f.update(self._diff(r, rp, v, (ts - t) * 0.1, "cam"), cam_age=ts - t, cam_first=c[0][0],
                     cam_rate=sum(ts - q[0] < 10 for q in c[max(0, i - 10):i]))
            if i > 1:
                f["cam_interval"] = t - c[i - 2][0]
                f["cam_max_gap"] = max(b[0] - a[0] for a, b in zip(c[max(0, i - 20):i - 1], c[max(0, i - 20) + 1:i]))
        if (ts, st) in self.bsm:
            f.update(self._diff(r, *self.bsm[(ts, st)], 0.0, "bsm"))
        return f
