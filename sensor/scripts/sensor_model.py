"""
Algi modeli ve arac ici fuzyon (S1 3.3): sahne + gorunurluk -> temiz CPM kayitlari (`sensorIDs[]` ve sensor listesiyle). CARLA, GPU gerekmez.

  python scripts/sensor_model.py build --root R --out D --workers 4 [--conditions day night rain fog] [--arms S1 S3 MIX S4] [--senders all|core]

Cikti D/<kosul>/<kol>/<sid>.jsonl.xz (inject_offline'in temiz kayit semasi, groundTruthID satir icinde), D/done/<sid>.json (sayimlar, SHA-256),
D/config.json (butun parametreler). Biten sahne atlanir; baska parametreyle yazilmis D reddedilir.

Adimlar: (1) tespit: sinif ve sensor turune gore olasilik x uzaklik x gorunen pay x kosul; kacirmalar zamanda iliskili (Gauss AR(1) esigi,
marjinal olasilik korunur). (2) olcum: gorus dogrultusunda ve yanalda ayri hata. (3) fuzyon: ters kovaryans agirlikli birlestirme, tek nesne,
`sensorIDs` = o tikte tespit eden sensorler; hiz nesne basina iz suzgecinden gecer (track_velocity). (4) yanlis pozitif: tek sensorlu kisa iz.

Ortak rastgele sayilar: her (gozlemci, hedef, tik, sensor) sayisi kosuldan ve koldan BAGIMSIZ cekilir. Sonuclari: gece tespitleri gunduz
tespitlerinin alt kumesidir; ayni donanimli gonderenin kaydi her kolda aynidir; 8 gonderenli hucre 38'linin alt kumesidir (--senders core).

PARAMETRELER KALIBRE DEGIL. "AP" = yayimlanmis ortalama kesinlik; tespit olasiligi degildir, ona yaklasim olarak kullanilir.
"""
import argparse
import copy
import hashlib
import json
import lzma
import math
import os
import sys
import time
import zlib
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from numba import njit
from scipy.signal import lfilter
from scipy.special import ndtri

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ckpt import atomic_write                                                     # noqa: E402
from cpm_encoder import carla_heading_to_etsi, carla_to_wgs84                     # noqa: E402
from sensor_geom import RSU_HEIGHT_M, SENSORS, mounts                                           # noqa: E402
from sensor_scene import Scene                                                    # noqa: E402

DT = 0.1
CLASSES = ("vehicle", "pedestrian", "motorcycle", "bicycle")
GROUP = ("lidar",) + ("camera",) * 6 + ("radar_front",) + ("radar_corner",) * 4   # SENSORS sirasiyla
ARMS = ("S1", "S3", "MIX", "S4")
HARDWARE = {"lidar": (1,), "basic": (2, 8), "mid": tuple(range(2, 13)), "full": tuple(range(1, 13))}
MIX_CORE, MIX_REST = {"basic": 3, "mid": 3, "full": 2}, {"basic": 11, "mid": 11, "full": 8}       # S1 4.3: 38'de 14/14/10

PARAMS = {
    # Tespit duzlugu. Lidar ve kamera: AP, S1e [P3]. Kose radari: AP, S1e [P4] PillarNet. On 4B radar: VARSAYIM (S1e "orta duzey").
    "p": {"lidar": {"vehicle": .869, "pedestrian": .865, "motorcycle": .718, "bicycle": .562},
          "camera": {"vehicle": .538, "pedestrian": .386, "motorcycle": .341, "bicycle": .264},
          "radar_front": {"vehicle": .50, "pedestrian": .25, "motorcycle": .35, "bicycle": .35},
          "radar_corner": {"vehicle": .418, "pedestrian": .074, "motorcycle": .010, "bicycle": .0}},
    # uzaklikla dusus 1 / (1 + exp((d - d50) / w)) ve ilan edilen menzil (m): VARSAYIM; lidar 80 m bugunku kurgu, kose 100 m [N4]
    "d50": {"lidar": 75.0, "camera": 55.0, "radar_front": 130.0, "radar_corner": 80.0},
    "w": {"lidar": 8.0, "camera": 8.0, "radar_front": 15.0, "radar_corner": 8.0},
    "range": {"lidar": 80.0, "camera": 100.0, "radar_front": 150.0, "radar_corner": 100.0},
    "full_at": 0.5,                  # gorunen pay bu degerde tespit tam; altinda dogrusal duser (VARSAYIM)
    "rho_miss": 0.95,                # AR(1); arac-lidar icin ortalama kacirma ~5 tik (K2 duzey 1 ile ayni)
    # konum hatasi sd (m) = a + b d, [dogrultuda, yanalda]. Lidar: AdverCPM dedektor titremesi (S1b; docs/S3 "Lidar karsilastirmasi"), eski
    # 0.1 + 0.02 d bunun 2-4 katiydi. Digerleri VARSAYIM (yon: S1 1.1)
    "pos": {"lidar": [[.1, .004], [.1, .004]], "camera": [[.3, .05], [.2, .01]],
            "radar_front": [[.4, .0], [.3, .01]], "radar_corner": [[.4, .0], [.3, .02]]},
    # hiz hatasi sd (m/s), [dogrultuda, yanalda]. Kamera: ortalama 1.55 m/s [S1-K3]'ten; digerleri VARSAYIM
    "vel": {"lidar": [.3, .3], "camera": [1.2, 1.2], "radar_front": [.1, 1.5], "radar_corner": [.1, 1.5]},
    "rho_err": {"lidar": 0.0, "camera": .9, "radar_front": .5, "radar_corner": .5},                 # VARSAYIM
    # iz suzgecinin ivme belirsizligi sd (m/s^2, eksen basina): on deney sahnelerinde araclarin gercek ivmesi 1.8-1.9 (S3 belgesi)
    "track_accel": 2.0,
    # yanlis pozitif: sensor basina tik basina yeni iz; tam donanimda toplam ~0.02 (K2 duzey 1). VARSAYIM
    "fp_rate": {"lidar": .004, "camera": .0015, "radar_front": .0014, "radar_corner": .0014}, "fp_len": 5.0, "fp_d": [5.0, 75.0],
    "gnss_sd": 0.5,                  # bugunku deger, VARSAYIM
}
_same = lambda v: {c: v for c in CLASSES}
# S1h bolum 2; yazilmayan carpan 1. Son ikisi duyarlilik ayaridir, ana dort kosulda degil.
NIGHT_CAM = {"vehicle": .89, "pedestrian": .59, "motorcycle": .46, "bicycle": .46}
CONDITIONS = {
    "day": {},
    "night": {"camera": NIGHT_CAM},
    "rain": {"camera": {"vehicle": .99, "pedestrian": .69, "motorcycle": .64, "bicycle": 1.0},
             "lidar": {"vehicle": 1.0, "pedestrian": .91, "motorcycle": 1.0, "bicycle": .78}},
    "fog": {"lidar": _same(.5), "camera": _same(.8)},
    "night_lidar_low": {"camera": NIGHT_CAM, "lidar": {"vehicle": 1.0, "pedestrian": .51, "motorcycle": 1.0, "bicycle": .56}},
    "fog_camera_low": {"lidar": _same(.5), "camera": _same(.55)},
}
MAIN_CONDITIONS = ("day", "night", "rain", "fog")


def _rng(*key):
    return np.random.default_rng([zlib.crc32(str(k).encode()) for k in key])


def _arr(d):
    """{tur: deger} -> SENSORS sirasiyla dizi."""
    return np.array([d[g] for g in GROUP], float)


def assign_hardware(arm, n_senders, sid, seed):
    """Gonderen sirasi (0-7 cekirdek) -> donanim adi. Yalniz senaryo kimligi ve tohumdan; saldiridan bagimsiz (S1 4.3)."""
    if arm != "MIX":
        return [{"S1": "lidar", "S3": "full", "S4": "mid"}[arm]] * n_senders
    out = []
    for part, mix in (("core", MIX_CORE), ("rest", MIX_REST)):
        pool = [h for h, n in mix.items() for _ in range(n)]
        out += list(_rng(seed, sid, "hw", part).permutation(pool))
    if n_senders > len(out):
        raise ValueError(f"{n_senders} gonderen > {len(out)}")
    return [str(h) for h in out[:n_senders]]


def p_detect(cls, dist, frac, condition="day", P=PARAMS):
    """Tespit olasiligi (K, 12). cls (K,) sinif sirasi; dist (K, 12) m; frac (K, 12) gorunen ornek payi. Menzil disi ve gorunmeyen = 0."""
    base = np.array([[P["p"][g][c] * CONDITIONS[condition].get(g.split("_")[0], {}).get(c, 1.0) for g in GROUP] for c in CLASSES])
    p = base[cls] / (1.0 + np.exp((dist - _arr(P["d50"])) / _arr(P["w"])))
    p = p * np.minimum(1.0, frac / P["full_at"])
    return np.where((dist <= _arr(P["range"])) & (frac > 0), p, 0.0)


def ar1(eps, rho):
    """Birim varyansli duragan AR(1), eksen 0 zaman. eps: (T, ...) bagimsiz normal."""
    if rho == 0:
        return eps
    e = eps * np.sqrt(1 - rho * rho)
    e[0] = eps[0]
    return lfilter([1.0], [1.0, -rho], e, axis=0)


def fuse(det, ux, uy, zr, zt, sr, st):
    """Ters kovaryans agirlikli birlestirme. det (K, M) bool; (ux, uy) sensor->hedef birim yonu; zr/zt dogrultuda/yanalda HATA,
    sr/st sd'leri. Dondurur (K, 2) birlesik hata (gonderen cercevesi); hic tespit yoksa NaN."""
    wr, wt = det / sr ** 2, det / st ** 2
    a = (wr * ux * ux + wt * uy * uy).sum(1)
    b = ((wr - wt) * ux * uy).sum(1)
    c = (wr * uy * uy + wt * ux * ux).sum(1)
    gx = (wr * zr * ux - wt * zt * uy).sum(1)
    gy = (wr * zr * uy + wt * zt * ux).sum(1)
    D = a * c - b * b
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(det.any(1)[:, None], np.stack([c * gx - b * gy, a * gy - b * gx], 1) / D[:, None], np.nan)


def vel_weight_sd(P=PARAMS):
    """(M, 2) hiz agirliklari icin sd: zamanda iliskili hata suzgecte daha az bilgi tasir, sd sqrt((1 + rho) / (1 - rho)) ile buyutulur."""
    rho = _arr(P["rho_err"])
    return np.array([P["vel"][g] for g in GROUP]) * np.sqrt((1 + rho) / (1 - rho))[:, None]


def info_matrix(det, ux, uy, sr, st):
    """Birlesik olcumun bilgi matrisi (ters kovaryans): (K, 3) = [xx, xy, yy]; `fuse` ile ayni agirliklar."""
    wr, wt = det / sr ** 2, det / st ** 2
    return np.stack([(wr * ux * ux + wt * uy * uy).sum(1), ((wr - wt) * ux * uy).sum(1), (wr * uy * uy + wt * ux * ux).sum(1)], 1)


@njit(cache=True)
def track_velocity(ti, key, z, J, n_key, accel):
    """Nesne basina sabit hizli Kalman suzgeci (yalniz gecmisi kullanir). Satirlar zamana gore sirali; z (K, 2) olculen hiz, J (K, 3) bilgi
    matrisi, ikisi de DONMEYEN eksenlerde. Iz ilk olcumle baslar; algilanmayan tiklerde yalniz belirsizlik artar."""
    last, x, C, out = np.full(n_key, -1), np.zeros((n_key, 2)), np.zeros((n_key, 3)), np.empty_like(z)
    for i in range(len(ti)):
        k = key[i]
        a, b, c = J[i, 0], J[i, 1], J[i, 2]
        if last[k] < 0:
            x[k] = z[i]
        else:
            q = (accel * DT) ** 2 * (ti[i] - last[k])
            pa, pb, pc = C[k, 0] + q, C[k, 1], C[k, 2] + q
            D = pa * pc - pb * pb
            a, b, c = a + pc / D, b - pb / D, c + pa / D
        D = a * c - b * b
        C[k, 0], C[k, 1], C[k, 2] = c / D, -b / D, a / D
        if last[k] >= 0:
            dx, dy = z[i, 0] - x[k, 0], z[i, 1] - x[k, 1]
            gx, gy = J[i, 0] * dx + J[i, 1] * dy, J[i, 1] * dx + J[i, 2] * dy
            x[k, 0] += C[k, 0] * gx + C[k, 1] * gy
            x[k, 1] += C[k, 1] * gx + C[k, 2] * gy
        last[k] = ti[i]
        out[i] = x[k]
    return out


def confidence(dist, z):
    """Bugunku guven modeli (cpm_encoder, attack_injector._conf_for_dist): sensor setine BAGLI DEGIL, yoksa sahte nesneyi ele verirdi."""
    return np.clip(1.0 - 0.005 * dist + 0.05 * z, 0.6, 1.0)


def sensor_infos(ext, bb, hw, P=PARAMS):
    """Gonderenin ilan ettigi sensorler (gonderen cercevesi; acilar kaydin x-ileri, y ekseni yonunde)."""
    m, out = mounts(ext) + bb, []
    for i, s in enumerate(SENSORS):
        if s.id not in HARDWARE[hw]:
            continue
        d = {"sensorID": s.id, "sensorType": s.kind, "range_m": P["range"][GROUP[i]]}
        if s.half < 180:
            d.update(fov_start_deg=(s.yaw - s.half) % 360, fov_end_deg=(s.yaw + s.half) % 360)
        out.append(dict(d, mount_x=round(float(m[i, 0]), 2), mount_y=round(float(m[i, 1]), 2)))
    return out


def ego_states(sc, k, gnss):
    """Tik basina gonderen alanlari; gonderen sahnede yoksa None. Ivme inject_offline.signed_accel_from_truth ile ayni tanim."""
    p, e, out, prev = sc.pose[:, k], sc.ext[k], [], None
    for t in range(len(p)):
        if np.isnan(p[t, 0]):
            out.append(None)
            prev = None
            continue
        acc = 0.0
        if prev is not None:
            y = math.radians(p[t, 5])
            acc = ((p[t, 6] - prev[0]) * math.cos(y) + (p[t, 7] - prev[1]) * math.sin(y)) / DT
            acc = 0.0 if abs(acc) > 20.0 else acc
        prev = p[t, 6:8]
        lat, lon, alt = carla_to_wgs84(p[t, 0] + gnss[t, 0], p[t, 1] + gnss[t, 1], p[t, 2])
        out.append(({"latitude": float(lat), "longitude": float(lon), "altitude": float(alt)},
                    {"speed": round(float(np.hypot(p[t, 6], p[t, 7])), 2), "heading": round(float(carla_heading_to_etsi(p[t, 5])), 1),
                     "acceleration": round(float(acc), 3), "length": round(2 * float(e[0]), 2), "width": round(2 * float(e[1]), 2),
                     "height": round(2 * float(e[2]), 2)}))
    return out


class Observer:
    """Tek gonderenin kosuldan ve donanimdan bagimsiz her seyi: gorunurluk satirlari, rastgele sayilar, yanlis pozitif izler."""

    def __init__(self, sc, k, rows, seed, P=PARAMS):
        """rows: (tik sirasi (K,), hedef (K,), gorunen ornek (K, 12)), yalniz bu gonderen."""
        self.sc, self.k, self.P = sc, k, P
        sid, st = sc.head["scenario_id"], sc.ids[k]
        T, N, M = len(sc.ticks), len(sc.ids), len(SENSORS)
        o = np.lexsort((rows[1], rows[0]))
        self.ti, self.g, n = rows[0][o], rows[1][o], rows[2][o]
        ego, tgt = sc.pose[self.ti, k], sc.pose[self.ti, self.g]
        yaw = np.radians(ego[:, 5])
        self.cs = c, s = np.cos(yaw), np.sin(yaw)
        rot = lambda dx, dy: np.stack([dx * c + dy * s, -dx * s + dy * c], 1)
        self.xy = rot(tgt[:, 0] - ego[:, 0], tgt[:, 1] - ego[:, 1])
        self.v = rot(tgt[:, 6], tgt[:, 7])
        self.z = tgt[:, 2] - ego[:, 2]
        self.cls = np.array([CLASSES.index(a["kind"]) for a in sc.actors])[self.g]
        mp = (mounts(sc.ext[k]) + sc.bb[k])[None]
        d3 = np.concatenate([np.broadcast_to(self.xy[:, None], (len(o), M, 2)), np.broadcast_to(self.z[:, None, None], (len(o), M, 1))], 2) - mp
        self.dist = np.linalg.norm(d3, axis=2)
        flat = np.maximum(np.hypot(d3[..., 0], d3[..., 1]), 1e-6)
        self.ux, self.uy = d3[..., 0] / flat, d3[..., 1] / flat
        self.frac = n / 9.0
        # ortak rastgele sayilar: sahnenin butun (tik, hedef, sensor) izgarasi icin, gorunurlukten de bagimsiz
        r = _rng(seed, sid, st, "olcum")
        self.zdet = ar1(r.standard_normal((T, N, M), np.float32), P["rho_miss"])[self.ti, self.g]
        e = r.standard_normal((T, N, M, 4), np.float32)
        for q in range(M):
            e[:, :, q] = ar1(e[:, :, q], P["rho_err"][GROUP[q]])
        e = e[self.ti, self.g]
        sd = np.array([[P["pos"][g][0] + [P["vel"][g][0]], P["pos"][g][1] + [P["vel"][g][1]]] for g in GROUP])   # (M, 2, [a, b, v])
        self.sr, self.st = (sd[:, i, 0] + sd[:, i, 1] * self.dist for i in (0, 1))
        self.vw = vel_weight_sd(P).T
        self.e = (e[..., 0] * self.sr, e[..., 1] * self.st, e[..., 2] * sd[:, 0, 2], e[..., 3] * sd[:, 1, 2])
        self.zconf = r.standard_normal((T, N))[self.ti, self.g]
        self.gnss = _rng(seed, sid, st, "gnss").normal(0, P["gnss_sd"], (T, 2))
        self.fps = self._false_positives(_rng(seed, sid, st, "fp"), T)
        # gonderene yerel kimlik: hedefler, sonra yanlis pozitifler; kosul ve donanimdan bagimsiz
        ids = _rng(seed, sid, st, "kimlik").choice(65536, N + len(self.fps), replace=False)
        self.oid, self.fp_oid = ids[:N].tolist(), ids[N:].tolist()
        # listede kalici rastgele yer (hedefler, sonra yanlis pozitifler) ve yanlis pozitifin yuksekligi: bu gonderenin gordugu bir aractan
        rs, zv = _rng(seed, sid, st, "sira"), self.z[self.cls == 0]
        key = rs.random(N + len(self.fps)).tolist()
        self.place = dict(zip(self.oid + self.fp_oid, key))
        self.fp_z = (rs.choice(zv, len(self.fps)) if len(zv) else np.zeros(len(self.fps))).round(2) + 0.0
        self.ego = ego_states(sc, k, self.gnss)

    def _false_positives(self, r, T):
        """[(sensor id, tik sirasi, {alanlar})]: tek sensorlu kisa izler; sensorun gorus acisi icinde dogar, T1 gibi DUNYA cercevesinde sabit
        hizla ilerler, gorus alanindan cikinca biter. Olcum hatasi durust nesneninki gibi: konum ve hizda sensorun sd'si ve zaman iliskisi,
        hiz iz suzgecinden gecer."""
        out, P, vw, pose = [], self.P, vel_weight_sd(self.P), self.sc.pose[:, self.k]
        for q, s in enumerate(SENSORS):
            g = GROUP[q]
            (a0, b0), (a1, b1) = P["pos"][g]
            for t0 in np.flatnonzero(r.random(T) < P["fp_rate"][g]):
                d = r.uniform(P["fp_d"][0], min(P["fp_d"][1], P["range"][g]))
                a = math.radians(s.yaw + r.uniform(-s.half, s.half))
                v, L = r.normal(0, 2.0, 2), int(r.geometric(1.0 / P["fp_len"]))
                noise, zc = ar1(r.standard_normal((L, 4)), P["rho_err"][g]), r.standard_normal(L)
                e = pose[t0:t0 + L]
                n = len(e) if not np.isnan(e[:, 0]).any() else int(np.isnan(e[:, 0]).argmax())
                if not n:
                    continue
                c, sn = np.cos(np.radians(e[:n, 5])), np.sin(np.radians(e[:n, 5]))
                world = lambda x, y, c=c, sn=sn: np.stack([x * c - y * sn, x * sn + y * c], 1)       # noqa: E731
                ego = lambda w, c=c, sn=sn: np.stack([w[:, 0] * c + w[:, 1] * sn, -w[:, 0] * sn + w[:, 1] * c], 1)     # noqa: E731
                vW = world(np.full(n, v[0]), np.full(n, v[1]))[0]                                    # dogusta cekilen hiz, mutlak
                start = e[0, :2] + world(np.full(n, d * math.cos(a)), np.full(n, d * math.sin(a)))[0]
                p = ego(start + vW * np.arange(n)[:, None] * DT - e[:n, :2])
                D = np.maximum(np.hypot(*p.T), 1e-6)
                off = (np.degrees(np.arctan2(p[:, 1], p[:, 0])) - s.yaw + 180) % 360 - 180
                bad = (D > P["range"][g]) | (np.abs(off) > s.half + 1e-6)
                n = int(bad.argmax()) if bad.any() else n
                u = p / D[:, None]
                t = np.stack([-u[:, 1], u[:, 0]], 1)
                dv = noise[:len(p), 2:3] * P["vel"][g][0] * u + noise[:len(p), 3:4] * P["vel"][g][1] * t
                uw = world(*u.T)
                J = info_matrix(np.ones((len(p), 1), bool), uw[:, :1], uw[:, 1:], vw[q, 0], vw[q, 1])
                vm = ego(track_velocity(np.arange(len(p)), np.zeros(len(p), np.int64), vW + world(*dv.T), J, 1, P["track_accel"]))
                p = p + noise[:len(p), :1] * (a0 + b0 * D)[:, None] * u + noise[:len(p), 1:2] * (a1 + b1 * D)[:, None] * t
                out.append((s.id, [(int(t0) + j, p[j], vm[j], float(confidence(np.hypot(*p[j]), zc[j]))) for j in range(n)]))
        return out

    def detections(self, condition):
        """(K, 12) bool; donanimdan bagimsiz."""
        with np.errstate(divide="ignore"):
            return self.zdet < ndtri(p_detect(self.cls, self.dist, self.frac, condition, self.P))

    def _velocity(self, keep, d, ux, uy, vr, vt):
        """Yayimlanan hiz (gonderen cercevesi): birlesik olcum, dunya eksenlerinde iz suzgecinden gecer."""
        c, s = self.cs[0][keep], self.cs[1][keep]
        v = self.v[keep] + fuse(d, ux, uy, vr, vt, *self.vw)
        world = np.stack([v[:, 0] * c - v[:, 1] * s, v[:, 0] * s + v[:, 1] * c], 1)
        J = info_matrix(d, ux * c[:, None] - uy * s[:, None], ux * s[:, None] + uy * c[:, None], *self.vw)
        w = track_velocity(self.ti[keep], self.g[keep], world, J, len(self.sc.ids), self.P["track_accel"])
        return np.stack([w[:, 0] * c + w[:, 1] * s, -w[:, 0] * s + w[:, 1] * c], 1)

    def records(self, condition, hw, det=None):
        """Tik basina bir temiz CPM kaydi (dict) uretir."""
        sc, st = self.sc, self.sc.ids[self.k]
        det = (self.detections(condition) if det is None else det) & np.isin([s.id for s in SENSORS], HARDWARE[hw])
        keep = np.flatnonzero(det.any(1))
        d = det[keep]
        ux, uy = self.ux[keep], self.uy[keep]
        er, et, vr, vt = (x[keep] for x in self.e)
        pos = self.xy[keep] + fuse(d, ux, uy, er, et, self.sr[keep], self.st[keep])
        vel = self._velocity(keep, d, ux, uy, vr, vt)
        conf = confidence(np.hypot(*pos.T), self.zconf[keep]).round(3).tolist()
        pos, vel, z = (pos.round(2) + 0.0).tolist(), (vel.round(2) + 0.0).tolist(), (self.z[keep].round(2) + 0.0).tolist()
        objs = [[] for _ in sc.ticks]
        for j, i in enumerate(keep):
            g = int(self.g[i])
            objs[self.ti[i]].append(_obj(self.oid[g], pos[j], z[j], vel[j], sc.actors[g]["kind"], conf[j],
                                         (np.flatnonzero(d[j]) + 1).tolist(), sc.ids[g]))
        for (s, obs), oid, zf in zip(self.fps, self.fp_oid, self.fp_z.tolist()):
            if s in HARDWARE[hw]:
                for t, p, v, cf in obs:
                    objs[t].append(_obj(oid, p.round(2).tolist(), zf, v.round(2).tolist(), "vehicle", round(cf, 3), [s], None))
        for o in objs:
            o.sort(key=lambda x: self.place[x["objectID"]])
        info, sid = sensor_infos(sc.ext[self.k], sc.bb[self.k], hw, self.P), sc.head["scenario_id"]
        for i, t in enumerate(sc.ticks):
            if self.ego[i] is None:
                continue
            gdt = int(t * 100) % 65536
            yield {"protocolVersion": 2, "messageID": 14, "stationID": st, "generationDeltaTime": gdt,
                   "managementContainer": {"stationID": st, "referencePosition": self.ego[i][0], "generationDeltaTime": gdt},
                   "stationDataContainer": {"vehicleData": self.ego[i][1]}, "sensors": info, "perceivedObjects": objs[i],
                   "numberOfPerceivedObjects": len(objs[i]), "scenarioID": sid, "timestep": t, "label": "benign"}


def _obj(oid, p, z, v, cls, conf, sensors, gt):
    return {"objectID": oid, "xDistance": p[0], "yDistance": p[1], "zDistance": z, "xSpeed": v[0], "ySpeed": v[1],
            "objectClassification": cls, "detectionConfidence": conf, "groundTruthID": gt, "isMalicious": False, "attackType": None,
            "sensorIDs": sensors}


def observers(sc, vis, seed, senders=None, P=PARAMS):
    """Gonderen sirasiyla Observer uretir. vis: npz (t, obs, tgt, n). senders: ilk kac gonderen (None: hepsi)."""
    ts = np.asarray(vis["t"])
    at = {t: i for i, t in enumerate(sc.ticks)}
    ti = np.array([at[int(t)] for t in ts], int)
    obs, tgt, n = np.asarray(vis["obs"]), np.asarray(vis["tgt"]).astype(int), np.asarray(vis["n"])
    for k in sc.senders[:senders]:
        m = obs == k
        yield Observer(sc, k, (ti[m], tgt[m], n[m]), seed, P)


def rsu_ids(sc):
    """RSU istasyon kimlikleri: sahnedeki en buyuk aktor kimliginden sonra."""
    return [max(sc.ids) + 1 + r for r in range(len(sc.head.get("rsu", [])))]


def rsu_observers(sc, vis, seed, P=PARAMS):
    """Kavsaktaki RSU'lar (S1f K3), arac gozlemcisiyle ayni model: direkte tek lidar. Tespit egrisi, menzil (80 m) ve hata arac lidariyla ayni;
    boylece fark yalniz bakis noktasindan gelir (VARSAYIM). Konumu olculmus sayilir, GNSS hatasi yok; hep durusttur."""
    at = {t: i for i, t in enumerate(sc.ticks)}
    ti, obs = np.array([at[int(t)] for t in vis["t"]], int), np.asarray(vis["obs"])
    N, T = len(sc.ids), len(sc.ticks)
    for r, (st, p) in enumerate(zip(rsu_ids(sc), sc.head.get("rsu", []))):
        s = copy.copy(sc)                                        # sahneye boyutsuz, duran bir gozlemci eklenir; sc degismez
        me = np.zeros((T, 1, sc.pose.shape[2]))
        me[:, 0, [0, 1, 2, 5]] = p["x"], p["y"], p["z"], p["yaw"]
        s.pose, s.ids = np.concatenate([sc.pose, me], 1), sc.ids + [st]
        s.actors = sc.actors + [{"id": st, "kind": "vehicle", "type_id": "rsu"}]      # sinif kullanilmaz: RSU hicbir gozlemcinin hedefi degil
        s.ext = np.concatenate([sc.ext, np.zeros((1, 3))])
        s.bb = np.concatenate([sc.bb, [[0.0, 0.0, RSU_HEIGHT_M - 0.2]]])              # mounts(): cati lidari kutu merkezinden 0.2 m yukarida
        m = obs == -(r + 1)
        yield Observer(s, N, (ti[m], np.asarray(vis["tgt"]).astype(int)[m], np.asarray(vis["n"])[m]), seed, dict(P, gnss_sd=0.0))


def rsu_records(ob, condition):
    """RSU'nun temiz CPM kayitlari: arac kaydiyla ayni sema + `stationType` 15 (roadSideUnit). Hiz, ivme ve boyutlar 0."""
    for r in ob.records(condition, "lidar"):
        yield dict(r, stationType=15)


class _Sink:
    """xz dosyasina akis + SHA-256 (acilmis icerik); ham hali diske yazilmaz, yarim dosya asil adla gorunmez."""

    def __init__(self, path, preset):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.tmp = path, path.with_name(path.name + f".tmp{os.getpid()}")
        self.f, self.h, self.c = lzma.open(self.tmp, "wb", preset=preset), hashlib.sha256(), Counter()

    def write(self, r):
        b = (json.dumps(r, separators=(",", ":")) + "\n").encode()
        self.f.write(b)
        self.h.update(b)
        self.c["records"] += 1
        self.c["bytes"] += len(b)
        for o in r["perceivedObjects"]:
            self.c["objects"] += 1
            self.c["false_positive"] += o["groundTruthID"] is None
            self.c["multi_sensor"] += len(o["sensorIDs"]) > 1

    def close(self):
        self.f.close()
        os.replace(self.tmp, self.path)
        return dict(self.c, sha256=self.h.hexdigest())


def _build(a):
    f, root, out, cfg = a
    t0 = time.time()
    sc = Scene(f)
    sid, seed = sc.head["scenario_id"], cfg["seed"]
    n = 8 if cfg["senders"] == "core" else None
    hw = {arm: assign_hardware(arm, len(sc.senders), sid, seed) for arm in cfg["arms"]}
    sinks = {(c, arm): _Sink(out / c / arm / f"{sid}.jsonl.xz", cfg["preset"]) for c in cfg["conditions"] for arm in cfg["arms"]}
    with np.load(Path(root) / "vis" / f"{sid}.npz") as z:
        vis = {k: z[k] for k in z.files}
    for i, ob in enumerate(observers(sc, vis, seed, n)):
        for c in cfg["conditions"]:
            det, memo = ob.detections(c), {}
            for arm in cfg["arms"]:
                h = hw[arm][i]
                if h not in memo:
                    memo[h] = list(ob.records(c, h, det))
                for r in memo[h]:
                    sinks[(c, arm)].write(r)
    stats = {f"{c}/{arm}": s.close() for (c, arm), s in sinks.items()}
    done = {"scenario_id": sid, "hardware": {arm: dict(zip(map(str, (sc.ids[k] for k in sc.senders[:n])), v)) for arm, v in hw.items()}, "files": stats,
            "actors": sc.ids + rsu_ids(sc),
            "seconds": round(time.time() - t0, 1)}
    atomic_write(out / "done" / f"{sid}.json", lambda w: w.write(json.dumps(done).encode()))
    r = sum(s["records"] for s in stats.values())
    return f"{sid}: {r} kayit, {done['seconds']:.0f} s ({r / max(done['seconds'], .1):.0f} kayit/s)"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    b = p.add_subparsers(dest="cmd", required=True).add_parser("build")
    b.add_argument("--root", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--workers", type=int, default=4)
    b.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(MAIN_CONDITIONS))
    b.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    b.add_argument("--senders", choices=("all", "core"), default="all")
    b.add_argument("--seed", type=int, default=2026)
    b.add_argument("--preset", type=int, default=6, help="xz duzeyi")
    a = p.parse_args(argv)
    cfg = {"conditions": a.conditions, "arms": a.arms, "senders": a.senders, "seed": a.seed, "preset": a.preset, "params": PARAMS,
           "multipliers": {c: CONDITIONS[c] for c in a.conditions}}
    files = sorted((a.root / "scene").glob("*.scene.jsonl.xz"))
    if not files:
        sys.exit("sahne yok")
    missing = [f.name for f in files if not (a.root / "vis" / f"{f.name.split('.')[0]}.npz").exists()]
    if missing:
        sys.exit(f"gorunurluk eksik ({len(missing)}): {missing[:3]}; once visibility.py build")
    (a.out / "done").mkdir(parents=True, exist_ok=True)
    cp = a.out / "config.json"
    if cp.exists() and json.loads(cp.read_text()) != cfg:
        sys.exit(f"DUR: {a.out} baska parametreyle yazilmis; yeni dizin ver")
    if not cp.exists():
        atomic_write(cp, lambda w: w.write(json.dumps(cfg, indent=1).encode()))
    todo = [f for f in files if not (a.out / "done" / f"{f.name.split('.')[0]}.json").exists()]
    print(f"{len(files)} sahne, {len(todo)} islenecek", flush=True)
    with Pool(a.workers) as pool:
        for m in pool.imap_unordered(_build, [(f, a.root, a.out, cfg) for f in todo]):
            print(m, flush=True)


if __name__ == "__main__":
    main()
