"""
Saldirganin `sensorIDs[]` listesi (S1 4.2): uydurma ya da kaydirilmis nesneye, o konumda durust araclarda gorulen dagilimdan liste.

Kaynak ayni sahnenin TEMIZ kayitlaridir (SensorLibrary): kosul (gece, sis), ortulme ve yanlis pozitif kendiliginden icindedir, sahneler
(egitim/test) arasi bilgi tasinmaz. Saldirgan yalniz ilan ettigi sensorleri, yalniz gorus acisi ve menzili icinde yazar.

- Donanim: H'nin kitapligi, sensorleri H'yi iceren butun gozlemcilerden gelir; listeleri H ile kesistirilir. sensor_model'deki ortak rastgele
  sayilar nedeniyle bu, ayni aracin H ile gorecegi listenin ta kendisidir.
- Ilk liste: ayni siniftan, konumca en yakin K gozlem icinden, listesi yeni konumu goren biri.
- Surerlik: sahte iz o gozlemin ait oldugu durust izi tik tik IZLER (listesi ve kayiplariyla). Durust iz biter ya da sahte konumdan uzaklasirsa
  yakinda, listesi (varsa bir onceki listesi de) sahteninkiyle ayni olan baska bir durust ize gecilir. Boylece sensorler durust izdeki gibi tek tek
  degisir; eskiden liste butunuyle yeniden cekiliyordu (degisim basina 1.9 sensor, durustte 1.2; docs/S3).
- Kacirma: izlenen durust iz o tikte algilanmadiysa uydurma nesne de algilanmaz.
- Hata: listeye gore, sensor_model ile ayni fuzyon, ayni zaman iliskisi ve hizda ayni iz suzgeci.
"""
import math
import random
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from sensor_cover import Coverage, mask_of
from sensor_model import DT, GROUP, PARAMS, fuse, info_matrix, vel_weight_sd
from world_frame import ego_yaw, latlon_to_en

K_NEAR = 100            # liste dagilimi icin en yakin gozlem sayisi
DONOR_STEP = 5          # kitapliga her 5. tik girer (ardisik tikler neredeyse ayni)
MAX_GAP = 50            # bundan uzun kayip "kacirma" degil, izin bitisi sayilir
FOLLOW_M = (4.0, 0.1)   # izlenen durust gozlem sahte konuma en cok a + b x uzaklik (m) kadar uzak olabilir
TERRAIN_M = 5.0         # uydurma aracin yuksekligi: dunya cercevesinde bu kadar yakin bir arac gozleminin mutlak yuksekliginden
M = len(GROUP)


def ids_of(mask):
    return [i for i in range(1, M + 1) if mask >> i & 1]


class SensorLibrary:
    """Bir sahnenin temiz kayitlarindan durust liste dagilimi ve zaman davranisi. Dunya gercegi (groundTruthID) kullanilmaz."""

    def __init__(self, recs):
        self.hw, self.rows = {}, defaultdict(list)                     # istasyon -> donanim; (istasyon, sinif) -> [t, oid, x, y, z, maske]
        for r in recs:
            st = r["stationID"]
            if st not in self.hw:
                self.hw[st] = mask_of(s["sensorID"] for s in r["sensors"])
            for o in r["perceivedObjects"]:
                self.rows[(st, o["objectClassification"])].append(
                    (r["timestep"], o["objectID"], o["xDistance"], o["yDistance"], o["zDistance"], mask_of(o["sensorIDs"])))
        self.rows = {k: np.array(v, float) for k, v in self.rows.items()}
        self._memo = {}
        self._terrain(recs)

    def _terrain(self, recs):
        """Arazi: gonderenlerin kendi konumu ve gordukleri araclarin mutlak yuksekligi (irtifa + zDistance), dunya cercevesinde. Uydurma
        aracin zDistance'i eskiden gonderen cercevesindeki yakin bir gozlemdendi; o anki araziyle ilgisizdi (21 Ara, resid_probe: yerel sapma
        AUC 0.72)."""
        pts = []
        for r in recs:
            if r["timestep"] % DONOR_STEP:
                continue
            rp = r["managementContainer"]["referencePosition"]
            e, n = latlon_to_en(rp["latitude"], rp["longitude"])
            yaw = ego_yaw(r["stationDataContainer"]["vehicleData"]["heading"])
            c, s, alt = math.cos(yaw), math.sin(yaw), rp["altitude"]
            pts.append((e, n, alt))
            pts += [(e + o["xDistance"] * c - o["yDistance"] * s, n + o["xDistance"] * s + o["yDistance"] * c, alt + o["zDistance"])
                    for o in r["perceivedObjects"] if o["objectClassification"] == "vehicle"]
        self.ground = np.array(pts, float).reshape(-1, 3)
        self.ground_tree = cKDTree(self.ground[:, :2]) if len(pts) else None

    def height(self, X, Y):
        """(X, Y)'ye TERRAIN_M icindeki en yakin arac gozleminin mutlak yuksekligi; yoksa None."""
        if self.ground_tree is None:
            return None
        d, i = self.ground_tree.query((X, Y))
        return float(self.ground[i, 2]) if d <= TERRAIN_M else None

    def get(self, hw, cls):
        """Fit; bu donanim ve sinifta hic gozlem yoksa None."""
        if (hw, cls) not in self._memo:
            self._memo[(hw, cls)] = self._fit(hw, cls)
        return self._memo[(hw, cls)]

    def _fit(self, hw, cls):
        parts = []
        for i, ((st, c), a) in enumerate(sorted(self.rows.items())):
            if c == cls and self.hw[st] & hw == hw:
                m = a[:, 5].astype(int) & hw
                parts.append(np.c_[a, np.full(len(a), i)][m > 0])
        if not parts or not sum(map(len, parts)):
            return None
        a = np.concatenate(parts)
        a = a[np.lexsort((a[:, 0], a[:, 1], a[:, 6]))]                  # gonderen, nesne, tik: satir i + 1 ayni izin sonraki gozlemi
        return Fit(a, a[:, 5].astype(int) & hw)


class Fit:
    """Bir donanim ve sinifin durust gozlemleri, iz sirasiyla. step[i]: ayni izin sonraki gozlemine tik sayisi (0: iz bitti)."""

    def __init__(self, a, mask):
        self.xy, self.zd, self.mask = a[:, 2:4], a[:, 4], mask
        g = np.where((a[1:, 1] == a[:-1, 1]) & (a[1:, 6] == a[:-1, 6]), a[1:, 0] - a[:-1, 0], 0).astype(int)
        self.step = np.r_[np.where(g <= MAX_GAP, g, 0), 0]
        self.prev = np.r_[0, np.where(self.step[:-1] == 1, mask[:-1], 0)]          # bir onceki tikteki liste; algilanmadiysa 0
        self.rows = np.flatnonzero(a[:, 0] % DONOR_STEP == 0)
        if not len(self.rows):
            self.rows = np.arange(len(a))
        self.tree = cKDTree(self.xy[self.rows])

    def near(self, x, y, c):
        """(x, y)'ye en yakin, listesi yalniz c'deki sensorlerden olusan en cok K_NEAR satir; yoksa bos."""
        n = len(self.rows)
        for k in (K_NEAR, 20 * K_NEAR, n):
            i = self.rows[np.atleast_1d(self.tree.query((x, y), k=min(k, n))[1])]
            i = i[(self.mask[i] & ~c) == 0][:K_NEAR]
            if len(i) or k >= n:
                return i


class FakePerception:
    """Tek saldirganin sahte algisi. Iz anahtari basina durum: liste, gorunme, sensor hatalari."""

    def __init__(self, lib, sensors, seed):
        self.lib, self.cov = lib, Coverage(sensors)
        self.rng, self.nrng = random.Random(seed), np.random.default_rng(seed)
        self.lists, self.err, self.trk = {}, {}, {}                     # lists: iz -> [tik, liste, bir onceki liste, satir, satirdan beri tik]
        self.zst = {}                                                   # iz -> (ilk z, son satir, son z, ofset)
        self.zg = {}                                                    # iz -> son arazi yuksekligi
        self.vw = vel_weight_sd()

    def covers(self, x, y, cls="vehicle"):
        return self.cov.at(x, y, cls) != 0

    def _near(self, x, y, cls, c=None):
        fit, c = self.lib.get(self.cov.hw, cls), self.cov.at(x, y, cls) if c is None else c
        return fit, fit.near(x, y, c) if fit is not None and c else ()

    def z(self, x, y, cls):
        """Yukseklik farki: yakin bir durust gozlemden (uydurma nesnede sabit 0.0 ele verirdi)."""
        fit, i = self._near(x, y, cls)
        return round(float(fit.zd[self.rng.choice(i.tolist())]), 2) if len(i) else 0.0

    def ground_z(self, x, y, ref):
        """Gonderen cercevesindeki (x, y) icin arazinin gonderene gore yuksekligi; ref = (lat, lon, irtifa, heading). Bilinmiyorsa None."""
        if self.lib is None or ref is None:
            return None
        lat, lon, alt, hd = ref
        e, n = latlon_to_en(lat, lon)
        yaw = ego_yaw(hd)
        c, s = math.cos(yaw), math.sin(yaw)
        h = self.lib.height(e + x * c - y * s, n + x * s + y * c)
        return None if h is None else h - alt

    def z_track(self, key, z0, x, y, ref, cls="vehicle"):
        """Uydurma izin bu tikteki yuksekligi: arazi biliniyorsa oradan; bilinmiyorsa son arazi degerinden (yoksa z0) z_follow ile."""
        g = self.ground_z(x, y, ref)
        if g is not None:
            self.zg[key] = g
            self.zst.pop(key, None)
            return round(g, 2)
        return self.z_follow(key, self.zg.get(key, z0), cls)

    def pos_sd(self, ids, x, y):
        """Bu listenin (x, y)'deki birlesik konum hatasi (eksen basina sd, m); sensor_model ile ayni agirliklar."""
        j = np.array(ids) - 1
        d = np.array([(x - self.cov.mount[i][0], y - self.cov.mount[i][1]) for i in ids])
        dist = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)
        ux, uy = (d / dist[:, None]).T[:, None]
        p = np.array([PARAMS["pos"][GROUP[k]] for k in j])
        sr, st = (p[:, i, 0] + p[:, i, 1] * dist for i in (0, 1))
        J = info_matrix(np.ones((1, len(j)), bool), ux, uy, sr[None], st[None])[0]
        return math.sqrt(np.trace(np.linalg.inv(np.array([[J[0], J[1]], [J[1], J[2]]]))) / 2)

    def extra_noise(self, key, ts, real, x0, y0, ids, x, y):
        """Gercek nesne sahte konuma kaydirilinca (T8b) eksik kalan konum hatasi: gercek liste (x0, y0)'de sd0 ile olculmustu, sahte liste
        (x, y)'de sd1 ister; eklenen hata sd1 * sqrt(1 - (sd0/sd1)^2), zamanda durust hatayla ayni iliskiyle. Eskiden yoktu: uydurma iz
        durustten duzgundu (21 Ara, resid_probe: const_pos_vel_gap her hiz diliminde kucuk, hiza katmanli AUC 0.77)."""
        s0, s1 = self.pos_sd(real, x0, y0), self.pos_sd(ids, x, y)
        k = math.sqrt(max(0.0, 1.0 - (s0 / s1) ** 2)) if s1 > 0 else 0.0
        dp, _ = self.noise(key, ts, ids, x, y)
        return k * dp

    def z_follow(self, key, z0, cls="vehicle"):
        """Uydurma izin bu tikteki yuksekligi: z0'dan baslar, izlenen durust izin (lists'teki satir) yukseklik degisimini aynen alir. Durust
        iz degisince ofset yeniden kurulur (sicrama yok); izlenen satir yoksa son deger. Eskiden iz boyunca sabitti (o_zsd AUC 0.60-0.68).
        draw()'dan sonra cagrilir."""
        fit, s, st = self.lib.get(self.cov.hw, cls), self.lists.get(key), self.zst.get(key)
        if st is not None and st[0] != z0:                             # ayni anahtar yeni bir izde (yeni z0): bastan
            st = None
        r = s[3] if s is not None else None
        if fit is None or r is None:
            z = z0 if st is None else st[2]
            self.zst[key] = (z0, None if st is None else st[1], z, None if st is None else st[3])
            return round(float(z), 2)
        if st is None or st[1] is None:
            off = (z0 if st is None else st[2]) - fit.zd[r]
        elif r >= st[1] and (r == st[1] or bool(np.all(fit.step[st[1]:r] > 0))):     # ayni durust iz, ileri
            off = st[3]
        else:
            off = st[2] - fit.zd[r]
        z = float(fit.zd[r] + off)
        self.zst[key] = (z0, r, z, off)
        return round(z, 2)

    def draw(self, key, ts, x, y, cls, persist=True, misses=False):
        """Bu konum icin sensor listesi; saldirganin hicbir sensoru goremiyorsa None. misses: izlenen durust iz bu tikte algilanmadiysa da None
        (uydurma nesne); gercekten algilanan nesnede kayip atlanir, durust izin sonraki gozlemine gecilir."""
        s, c = self.lists.get(key) if persist else None, self.cov.at(x, y, cls)
        if not c:
            return None
        if s is None:
            fit, i = self._near(x, y, cls, c)
            if not len(i):
                return None
            r = self.rng.choice(i.tolist())
            s = self.lists[key] = [ts, int(fit.mask[r]), int(fit.prev[r]), r, 0]
            return ids_of(s[1])
        n, seen = ts - s[0], True
        s[0] = ts
        for _ in range(n):
            seen = self._advance(s, x, y, cls, c, misses)
        return ids_of(s[1]) if seen else None

    def _advance(self, s, x, y, cls, c, misses):
        """Izi bir tik ilerletir; nesne bu tikte algilandi mi. s: lists'teki durum, yerinde degisir."""
        fit, (_, m, before, r, lag) = self.lib.get(self.cov.hw, cls), s
        if fit is None:
            s[1] = m & c or m
            return True
        tol = FOLLOW_M[0] + FOLLOW_M[1] * math.hypot(x, y)
        fits = lambda j: not fit.mask[j] & ~c and math.hypot(fit.xy[j, 0] - x, fit.xy[j, 1] - y) <= tol      # noqa: E731
        if r is None or not fit.step[r] or (lag + 1 >= fit.step[r] or not misses) and not fits(r + 1):
            i = fit.near(x, y, c)                                      # baska durust ize gec: listesi ayni (yoksa en az farkli) olan
            if not len(i):
                s[1:] = [m & c or m, m, None, 0]
                return True
            go = i[fit.step[i] > 0]
            go = go[[fits(j + 1) for j in go]] if len(go) else go
            i = go if len(go) else i
            d = np.array([2 * bin(q ^ (m & c)).count("1") for q in fit.mask[i].tolist()]) + (fit.prev[i] != before)
            r, lag = int(self.rng.choice(i[d == d.min()].tolist())), 0
            if fit.mask[r] != m or not len(go):                        # liste burada degisti (ya da izin devami uymuyor): gecis bu tiktir
                s[1:] = [int(fit.mask[r]), m, r, 0]
                return True
        if misses and lag + 1 < fit.step[r]:
            s[2:] = [0, r, lag + 1]
            return False
        s[1:] = [int(fit.mask[r + 1]), m if lag == 0 else 0, r + 1, 0]
        return True

    def redraw(self, key, ts, x, y, cls, real):
        """Gercekten algilanan, konumu puruzsuz kaydirilan nesne (T2/T5 v4, T8b): iz gercek listeden baslar, sonra sahte konuma uyar."""
        if key not in self.lists:
            self.lists[key] = [ts - 1, mask_of(real), 0, None, 0]
        return self.draw(key, ts, x, y, cls)

    def noise(self, key, ts, ids, x, y, vel=(0.0, 0.0), yaw=0.0):
        """Listeye uyan (konum hatasi (2,), yayimlanan hiz (2,)), gonderen cercevesi. vel: izin gercek hizi, dunya eksenlerinde; suzgec de
        durust nesnedeki gibi orada calisir (hizlanan izde ayni gecikme). vel verilmezse ikinci deger yalniz hiz hatasidir."""
        rho = np.array([PARAMS["rho_err"][g] for g in GROUP])[:, None]
        new, old = self.nrng.standard_normal((M, 4)), self.err.get(key)
        if old is not None:
            r = rho ** max(0, ts - old[0])
            new = r * old[1] + np.sqrt(1 - r * r) * new
        self.err[key] = (ts, new)
        j = np.array(ids) - 1
        d = np.array([(x - self.cov.mount[i][0], y - self.cov.mount[i][1]) for i in ids])
        dist = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)
        ux, uy = (d / dist[:, None]).T[:, None]
        p = np.array([PARAMS["pos"][GROUP[k]] for k in j])
        v = np.array([PARAMS["vel"][GROUP[k]] for k in j])
        sr, st = (p[:, i, 0] + p[:, i, 1] * dist for i in (0, 1))
        on, e, (vr, vt) = np.ones((1, len(j)), bool), new[j], self.vw[j].T
        dv = fuse(on, ux, uy, (e[:, 2] * v[:, 0])[None], (e[:, 3] * v[:, 1])[None], vr[None], vt[None])[0]
        c, s = math.cos(yaw), math.sin(yaw)
        J = info_matrix(on, ux * c - uy * s, ux * s + uy * c, vr, vt)[0]
        w = self._track(key, ts, np.array([vel[0] + dv[0] * c - dv[1] * s, vel[1] + dv[0] * s + dv[1] * c]), J)
        return (fuse(on, ux, uy, (e[:, 0] * sr)[None], (e[:, 1] * st)[None], sr[None], st[None])[0],
                np.array([w[0] * c + w[1] * s, -w[0] * s + w[1] * c]))

    def _track(self, key, ts, z, J):
        """sensor_model.track_velocity'nin tek adimi: z olculen hiz, J bilgi matrisi, ikisi de dunya eksenlerinde."""
        J, old = np.array([[J[0], J[1]], [J[1], J[2]]]), self.trk.get(key)
        if old is None:
            x, C = z, np.linalg.inv(J)
        else:
            C = np.linalg.inv(np.linalg.inv(old[2] + np.eye(2) * (PARAMS["track_accel"] * DT) ** 2 * max(0, ts - old[0])) + J)
            x = old[1] + C @ J @ (z - old[1])
        self.trk[key] = (ts, x, C)
        return x
