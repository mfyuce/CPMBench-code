"""
Sensor montaji ve gorunurluk geometrisi (S2a bolum 1-2, D yolu). CARLA gerekmez.

Cerceve: CARLA (sol elli; x ileri, y saga, z yukari; derece). `cpm_encoder` dunyayi (dogu, kuzey) = (x, y) diye yazdigindan ayni
acilar CPM'in ego cercevesinde de gecerlidir. Kutular yonludur (OBB). Isin, hedefin ornek noktasina gider; gozlemcinin ve hedefin
kendi kutusu engel sayilmaz. Baslangici ya da ucu icinde kalan SABIT kutu da sayilmaz (avlulu bina, kopru, tunel kutulari kaba).
"""
from collections import namedtuple

import numba as nb
import numpy as np

# yaw: bakis yonu, half: yatay yari aci, range_m: gorunurlugun hesaplandigi en buyuk uzaklik (sensor menzili hata modelinde ayrica
# kisitlanir), el: dusey aci araligi (derece). Kaynaklar S1 1.1 ve S2a bolum 1; yan/arka kamera menzili ve dusey acilar VARSAYIM.
Sensor = namedtuple("Sensor", "id name kind yaw half range_m el")
SENSORS = (
    Sensor(1, "lidar_roof", "lidar", 0.0, 180.0, 150.0, (-30.0, 10.0)),
    Sensor(2, "cam_front", "camera", 0.0, 60.0, 300.0, (-30.0, 30.0)),
    Sensor(3, "cam_front_left", "camera", -55.0, 35.0, 150.0, (-30.0, 30.0)),
    Sensor(4, "cam_front_right", "camera", 55.0, 35.0, 150.0, (-30.0, 30.0)),
    Sensor(5, "cam_back_left", "camera", -110.0, 35.0, 150.0, (-30.0, 30.0)),
    Sensor(6, "cam_back_right", "camera", 110.0, 35.0, 150.0, (-30.0, 30.0)),
    Sensor(7, "cam_back", "camera", 180.0, 55.0, 150.0, (-30.0, 30.0)),
    Sensor(8, "radar_front", "radar", 0.0, 60.0, 300.0, (-30.0, 30.0)),
    Sensor(9, "radar_front_left", "radar", -45.0, 75.0, 100.0, (-30.0, 30.0)),
    Sensor(10, "radar_front_right", "radar", 45.0, 75.0, 100.0, (-30.0, 30.0)),
    Sensor(11, "radar_back_left", "radar", -135.0, 75.0, 100.0, (-30.0, 30.0)),
    Sensor(12, "radar_back_right", "radar", 135.0, 75.0, 100.0, (-30.0, 30.0)),
)
RSU_SENSOR = Sensor(1, "rsu_pole", "lidar", 0.0, 180.0, 150.0, (-60.0, 10.0))      # direk ustu 360 derece: VARSAYIM
RSU_HEIGHT_M = 6.0                                                                # VARSAYIM
GAP_M = 0.05                        # montaj noktasi govdenin bu kadar disinda: referans lidar kendi aracina carpmasin

# hedef ornek noktalari: kutu merkezi + %80 kuculmus kutunun 8 kosesi
SAMPLES = np.array([(0, 0, 0)] + [(a, b, c) for a in (-.8, .8) for b in (-.8, .8) for c in (-.8, .8)], float)


def mounts(extent):
    """Yari olculer (ex, ey, ez) -> (12, 3) montaj noktalari, kutu MERKEZINE gore. Yukseklikler 1.56 m'lik nuScenes aracindan orani:
    kameralar cati hizasi, on radar 0.32 H, on kose 0.50 H, arka kose 0.34 H; cati lidari cati + 0.2 m."""
    ex, ey, ez = extent
    H = 2 * ez
    z = lambda r: r * H - ez
    roof, g = ez + GAP_M, GAP_M
    return np.array([
        (0.0, 0.0, ez + 0.2),
        (0.15 * ex, 0.0, roof),
        (0.15 * ex, -0.6 * ey, roof), (0.15 * ex, 0.6 * ey, roof),
        (-0.15 * ex, -0.6 * ey, roof), (-0.15 * ex, 0.6 * ey, roof),
        (-0.6 * ex, 0.0, roof),
        (ex + g, 0.0, z(0.32)),
        (ex + g, -ey - g, z(0.50)), (ex + g, ey + g, z(0.50)),
        (-ex - g, -ey - g, z(0.34)), (-ex - g, ey + g, z(0.34)),
    ])


def rotation(roll, pitch, yaw):
    """CARLA Transform matrisi (derece; skaler ya da dizi) -> (..., 3, 3), yerel -> dunya."""
    r, p, y = np.radians(np.broadcast_arrays(*(np.asarray(a, float) for a in (roll, pitch, yaw))))
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.stack([np.stack([cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr], -1),
                     np.stack([cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr], -1),
                     np.stack([sp, -cp * sr, cp * cr], -1)], -2)


def boxes_from_pose(loc, rot, bb_loc, extent):
    """Aktor pozu + yerel kutu -> (merkez (N,3), yari olcu (N,3), R (N,3,3))."""
    R = rotation(rot[:, 0], rot[:, 1], rot[:, 2])
    return loc + np.einsum("nij,nj->ni", R, bb_loc), np.asarray(extent, float), R


@nb.njit(cache=True, fastmath=False)
def _inside(p, c, e, R):
    for k in range(3):
        v = (p[0] - c[0]) * R[0, k] + (p[1] - c[1]) * R[1, k] + (p[2] - c[2]) * R[2, k]
        if abs(v) > e[k]:
            return False
    return True


@nb.njit(cache=True, fastmath=False)
def _blocks(o, d, c, e, R, rad2):
    """[o, o + d] dogru parcasi kutuyu kesiyor mu (dilim yontemi; once cevrel kure)."""
    wx, wy, wz = c[0] - o[0], c[1] - o[1], c[2] - o[2]
    dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    t = (wx * d[0] + wy * d[1] + wz * d[2]) / dd if dd > 0 else 0.0
    t = min(1.0, max(0.0, t))
    qx, qy, qz = wx - t * d[0], wy - t * d[1], wz - t * d[2]
    if qx * qx + qy * qy + qz * qz > rad2:
        return False
    lo, hi = 0.0, 1.0
    for k in range(3):
        a = -(wx * R[0, k] + wy * R[1, k] + wz * R[2, k])
        b = d[0] * R[0, k] + d[1] * R[1, k] + d[2] * R[2, k]
        if abs(b) < 1e-12:
            if abs(a) > e[k]:
                return False
            continue
        t1, t2 = (-e[k] - a) / b, (e[k] - a) / b
        if t1 > t2:
            t1, t2 = t2, t1
        lo, hi = max(lo, t1), min(hi, t2)
        if lo > hi:
            return False
    return True


@nb.njit(cache=True, fastmath=False)
def _visible(org, fwd, right, up, spec, pts, self_i, dc, de, dR, sc, se, sR, out):
    """Tek gozlemci. org (M,3); fwd/right/up (M,3): sensor eksenleri; spec (M,4): cos yok, (yari aci, menzil, el_lo, el_hi) radyan/m;
    pts (T,P,3) hedef ornekleri (hedef t = dinamik kutu t; dc bos olabilir: arac ortmesi yok); out (M,T,P): ornek gorunuyor mu."""
    M, T, P = org.shape[0], pts.shape[0], pts.shape[1]
    nd, ns = dc.shape[0], sc.shape[0]
    dr = np.empty(nd)
    for i in range(nd):
        dr[i] = de[i, 0] ** 2 + de[i, 1] ** 2 + de[i, 2] ** 2
    sr = np.empty(ns)
    for i in range(ns):
        sr[i] = se[i, 0] ** 2 + se[i, 1] ** 2 + se[i, 2] ** 2
    d = np.empty(3)
    for m in range(M):
        o = org[m]
        half, rng, lo, hi = spec[m]
        # menzil icindeki ve baslangici icermeyen sabit kutular
        cand = np.empty(ns, np.int64)
        nc = 0
        for i in range(ns):
            q = np.sqrt((sc[i, 0] - o[0]) ** 2 + (sc[i, 1] - o[1]) ** 2 + (sc[i, 2] - o[2]) ** 2)
            if q <= rng + np.sqrt(sr[i]) and not _inside(o, sc[i], se[i], sR[i]):
                cand[nc] = i
                nc += 1
        for t in range(T):
            if t == self_i:
                continue
            last = -1                                        # bir onceki noktayi kesen engel once denenir
            for p in range(P):
                q = pts[t, p]
                d[0], d[1], d[2] = q[0] - o[0], q[1] - o[1], q[2] - o[2]
                r2 = d[0] ** 2 + d[1] ** 2 + d[2] ** 2
                if r2 > rng * rng:
                    continue
                x = d[0] * fwd[m, 0] + d[1] * fwd[m, 1] + d[2] * fwd[m, 2]
                y = d[0] * right[m, 0] + d[1] * right[m, 1] + d[2] * right[m, 2]
                z = d[0] * up[m, 0] + d[1] * up[m, 1] + d[2] * up[m, 2]
                if abs(np.arctan2(y, x)) > half:
                    continue
                el = np.arctan2(z, np.sqrt(x * x + y * y))
                if el < lo or el > hi:
                    continue
                if last >= 0:
                    if last < nd:
                        if _blocks(o, d, dc[last], de[last], dR[last], dr[last]):
                            continue
                    elif _blocks(o, d, sc[last - nd], se[last - nd], sR[last - nd], sr[last - nd]) and \
                            not _inside(q, sc[last - nd], se[last - nd], sR[last - nd]):
                        continue
                hit = False
                for i in range(nd):
                    if i != self_i and i != t and i != last and _blocks(o, d, dc[i], de[i], dR[i], dr[i]):
                        hit, last = True, i
                        break
                if not hit:
                    for j in range(nc):
                        i = cand[j]
                        if _blocks(o, d, sc[i], se[i], sR[i], sr[i]) and not _inside(q, sc[i], se[i], sR[i]):
                            hit, last = True, nd + i
                            break
                out[m, t, p] = not hit


EMPTY = (np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 3, 3)))


def visible_mask(origin, R, mount_pts, sensors, self_i, dyn, static=EMPTY, samples=None, dyn_block=True):
    """Tek gozlemci, tek tik. origin: montajlarin goreli oldugu nokta (arac kutu merkezi ya da RSU), R: govde donusu,
    self_i: gozlemcinin dinamik kutu sirasi (RSU: -1), dyn/static: (merkez, yari olcu, R), samples: (P,3) birim kutu noktalari.
    dyn_block=False: oteki araclar engel sayilmaz. -> bool (M, T, P): ornek nokta gorunuyor mu."""
    dc, de, dR = dyn
    samples = SAMPLES if samples is None else samples
    org = origin + mount_pts @ R.T
    S = rotation(0.0, 0.0, np.array([s.yaw for s in sensors]))                       # sensor -> govde
    A = R @ S                                                                        # sensor -> dunya
    spec = np.array([(np.radians(s.half) + 1e-9, s.range_m, np.radians(s.el[0]), np.radians(s.el[1])) for s in sensors])
    pts = sample_points(dyn, samples)
    out = np.zeros((len(sensors), len(dc), len(samples)), np.bool_)
    f = np.ascontiguousarray
    _visible(f(org), f(A[:, :, 0]), f(A[:, :, 1]), f(A[:, :, 2]), spec, f(pts), self_i, *(f(x) for x in (dyn if dyn_block else EMPTY)),
             *(f(x) for x in static), out)
    return out


def sample_points(dyn, samples):
    """(T, P, 3) dunya noktalari."""
    dc, de, dR = dyn
    return dc[:, None, :] + np.einsum("tij,tpj->tpi", dR, samples[None] * de[:, None, :])


def visible_counts(origin, R, mount_pts, sensors, self_i, dyn, static=EMPTY):
    """visible_mask'in ornek toplami -> uint8 (M, T), 0..9."""
    return visible_mask(origin, R, mount_pts, sensors, self_i, dyn, static).sum(-1).astype(np.uint8)
