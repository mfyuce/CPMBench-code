"""
Sabit dunya taramasindan gorunurluk (S5, ucuncu yol; tasarim `docs/S5_sabit_dunya.md`). CARLA gerekmez.

Yontem: her (gozlemci montaji, hedef) icin hedefin acisal penceresine REFERANS LIDARIN ISIN IZGARASI atilir (yatay adim, dikey kanal
araligi). Isin hedefin modeline (yoksa kutusuna) carpiyorsa sayilir (`tot`); hedeften once baska bir aktorun modeline/kutusuna ya da
taranmis sabit dunyanin dolu vokseline carpmiyorsa ve sensorun gorus alani icindeyse gorunur sayilir (`seen`).
- Gozlemcinin kendisi engel sayilmaz (D yoluyla ayni). Hedefin `EPS_M` yakinindaki sabit voksel engel sayilmaz (yol yuzeyi, kaldirim).
- Izgara uyarlamali atilir (`CELL`; uretim ve karsilastirmada AYNI): dort kosesi ayni sinifta (gorunur, ayni engel, hedef disi)
  olan hucre o sinif sayilir, degilse bolunur. Maliyet pencerenin alanina degil engel kenarlarina bagli.
- Cikti D yoluyla ayni bicim: n = 0 (seen 0) ya da max(1, round(9 * seen / tot)), uint8 (`sensor_model` n / 9 kullanir).

  python scripts/visibility.py build --root R --scan        # vis/<sid>.npz bu yoldan (R/scan/<kasaba>.npz, R/scan/models.npz)
  python scripts/visibility.py compare --root R --scan --out u.csv
"""
import math
import sys
from pathlib import Path

import numba as nb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sensor_geom import RSU_HEIGHT_M, RSU_SENSOR, SENSORS, mounts, rotation       # noqa: E402

EPS_M = 0.35                     # ~ voksel kosegeni (0.2 * sqrt(3)); hedefe bu kadar yakin sabit carpma sayilmaz. VARSAYIM
CELL = 16                        # uyarlamali hucre kenarinin ust siniri (isin; pencerenin kisa kenarinin 1/4'u da asilmaz); 1 = tam
                                 # izgara. VARSAYIM, sahte dunyada olculdu (S5 bolum 4.4)
PROD_DAZ, PROD_DEL = 0.2, 0.25   # uretim izgarasi (derece): referans lidarin yatay adimi ve ~kanal araligi
PAD = math.radians(0.3)          # pencere payi: kutu koseleri yukseklik acisinin uc degerini kacirabilir; fazla isin yalniz sure


def ref_grid():
    from sensor_scene_gen import REF_CH, REF_DEG, REF_EL
    return REF_DEG, (REF_EL[1] - REF_EL[0]) / (REF_CH - 1)


# ── isin - voksel ───────────────────────────────────────────────────────────

@nb.njit(cache=True)
def _axis(o, d, i, g0, vox):
    """DDA ekseni: (adim, sonraki sinir t, sinirlar arasi t)."""
    if d > 0:
        return 1, ((i + 1) * vox + g0 - o) / d, vox / d
    if d < 0:
        return -1, (i * vox + g0 - o) / d, -vox / d
    return 0, np.inf, np.inf


@nb.njit(cache=True)
def _cell(p, g0, vox, n):
    i = int(math.floor((p - g0) / vox))
    return min(max(i, 0), n - 1)


@nb.njit(cache=True)
def _mix(x):
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB
    return x ^ (x >> 31)


@nb.njit(cache=True)
def _ray_seed(d):
    a = np.uint64(int(round(d[0] * 1e7)) & 0xFFFFFF)
    b = np.uint64(int(round(d[1] * 1e7)) & 0xFFFFFF)
    c = np.uint64(int(round(d[2] * 1e7)) & 0xFFFF)
    return _mix((a << np.uint64(40)) ^ (b << np.uint64(16)) ^ c)


@nb.njit(cache=True)
def _passes(hbits, prob, seed, b, k, j, i, B):
    """Ince/bitki vokseli bu isini gecirir mi (1 - prob olasilikla)."""
    for g in range(2):
        if (hbits[1 + g, b, k, j] >> i) & 1:
            if prob[g] >= 1.0:
                return False
            v = np.uint64(((b * B + k) * B + j) * B + i)
            u = float(_mix(seed ^ (v * np.uint64(0x9E3779B97F4A7C15))) >> np.uint64(11)) / 9007199254740992.0
            return u >= prob[g]
    return False


@nb.njit(cache=True)
def _dda_block(o, d, ta, tb, bits, hbits, prob, b, gx, gy, gz, vox, B):
    """Tek blok (alt kosesi gx,gy,gz) icinde [ta, tb] araliginda ilk dolu voksel -> giris t'si ya da inf.
    hbits[0]: yari voksel (zemin yuzeyi, `SparseVoxels.load(ground="surface")`): isin yalniz vokselin orta yuksekliginin altinda engellenir.
    hbits[1] ince (cit, direk, bariyer, levha), hbits[2] bitki: voksel isini prob[0] / prob[1] olasilikla durdurur (S5 bolum 8; isin ve
    voksel basina belirlenimci). prob 1 = tam voksel."""
    seed = _ray_seed(d)
    ext = hbits.shape[1] > 1                                    # yari/ince/bitki katmani var mi
    t = ta
    i = _cell(o[0] + d[0] * (t + 1e-7), gx, vox, B)
    j = _cell(o[1] + d[1] * (t + 1e-7), gy, vox, B)
    k = _cell(o[2] + d[2] * (t + 1e-7), gz, vox, B)
    sx, tx, dx = _axis(o[0], d[0], i, gx, vox)
    sy, ty, dy = _axis(o[1], d[1], j, gy, vox)
    sz, tz, dz = _axis(o[2], d[2], k, gz, vox)
    while True:
        if (bits[b, k, j] >> i) & 1 and ext and _passes(hbits, prob, seed, b, k, j, i, B):
            pass
        elif (bits[b, k, j] >> i) & 1:
            if not ext or not (hbits[0, b, k, j] >> i) & 1:
                return t
            zc = gz + (k + 0.5) * vox
            z0 = o[2] + d[2] * t
            if z0 < zc:
                return t
            tn = min(tx, ty, tz, tb)
            if o[2] + d[2] * tn < zc:
                return t + (zc - z0) / d[2]
        if tx < ty and tx < tz:
            t, i, tx = tx, i + sx, tx + dx
            if i < 0 or i >= B:
                return np.inf
        elif ty < tz:
            t, j, ty = ty, j + sy, ty + dy
            if j < 0 or j >= B:
                return np.inf
        else:
            t, k, tz = tz, k + sz, tz + dz
            if k < 0 or k >= B:
                return np.inf
        if t > tb:
            return np.inf


@nb.njit(cache=True)
def _slab(o, d, lo, hi):
    t0, t1 = -np.inf, np.inf
    for a in range(3):
        if d[a] == 0.0:
            if o[a] < lo[a] or o[a] > hi[a]:
                return np.inf, -np.inf
        else:
            u, v = (lo[a] - o[a]) / d[a], (hi[a] - o[a]) / d[a]
            if u > v:
                u, v = v, u
            t0, t1 = max(t0, u), min(t1, v)
    return t0, t1


@nb.njit(cache=True)
def _static_ray(o, d, tmax, lo, index, bits, hbits, prob, vox, B):
    """Seyrek dunyada [0, tmax] icinde ilk dolu voksel -> t ya da inf. Kaba izgarada blok blok, dolu blokta voksel voksel."""
    S = vox * B
    nx, ny, nz = index.shape
    g = np.empty(3)
    h = np.empty(3)
    for a in range(3):
        g[a] = lo[a] * S
    h[0], h[1], h[2] = g[0] + nx * S, g[1] + ny * S, g[2] + nz * S
    t0, t1 = _slab(o, d, g, h)
    t0, t1 = max(t0, 0.0), min(t1, tmax)
    if t0 > t1:
        return np.inf
    t = t0
    i = _cell(o[0] + d[0] * (t + 1e-7), g[0], S, nx)
    j = _cell(o[1] + d[1] * (t + 1e-7), g[1], S, ny)
    k = _cell(o[2] + d[2] * (t + 1e-7), g[2], S, nz)
    sx, tx, dx = _axis(o[0], d[0], i, g[0], S)
    sy, ty, dy = _axis(o[1], d[1], j, g[1], S)
    sz, tz, dz = _axis(o[2], d[2], k, g[2], S)
    while True:
        te = min(tx, ty, tz)
        b = index[i, j, k]
        if b >= 0:
            r = _dda_block(o, d, t, min(te, t1), bits, hbits, prob, b, g[0] + i * S, g[1] + j * S, g[2] + k * S, vox, B)
            if r <= t1:
                return r
        if te > t1:
            return np.inf
        if tx < ty and tx < tz:
            t, i, tx = tx, i + sx, tx + dx
            if i < 0 or i >= nx:
                return np.inf
        elif ty < tz:
            t, j, ty = ty, j + sy, ty + dy
            if j < 0 or j >= ny:
                return np.inf
        else:
            t, k, tz = tz, k + sz, tz + dz
            if k < 0 or k >= nz:
                return np.inf


@nb.njit(cache=True)
def _static_many(O, D, T, lo, index, bits, hbits, prob, vox, B, out):
    for n in range(O.shape[0]):
        out[n] = _static_ray(O[n], D[n], T[n], lo, index, bits, hbits, prob, vox, B)


def first_static(world, O, D, tmax):
    """Isinlar (N,3) baslangic, (N,3) birim yon, (N,) en cok uzaklik -> (N,) ilk sabit carpma (yoksa inf)."""
    O, D = np.ascontiguousarray(O, float).reshape(-1, 3), np.ascontiguousarray(D, float).reshape(-1, 3)
    out = np.empty(len(O))
    _static_many(O, D, np.broadcast_to(np.asarray(tmax, float), len(O)).copy(), *world.arrays(), out)
    return out


# ── isin - aktor (model ya da kutu) ─────────────────────────────────────────

@nb.njit(cache=True)
def _dda_dense(o, d, ta, tb, occ, off, nx, ny, nz, g, vox):
    t = ta
    i = _cell(o[0] + d[0] * (t + 1e-7), g[0], vox, nx)
    j = _cell(o[1] + d[1] * (t + 1e-7), g[1], vox, ny)
    k = _cell(o[2] + d[2] * (t + 1e-7), g[2], vox, nz)
    sx, tx, dx = _axis(o[0], d[0], i, g[0], vox)
    sy, ty, dy = _axis(o[1], d[1], j, g[1], vox)
    sz, tz, dz = _axis(o[2], d[2], k, g[2], vox)
    while True:
        if occ[off + (i * ny + j) * nz + k]:
            return t
        if tx < ty and tx < tz:
            t, i, tx = tx, i + sx, tx + dx
            if i < 0 or i >= nx:
                return np.inf
        elif ty < tz:
            t, j, ty = ty, j + sy, ty + dy
            if j < 0 or j >= ny:
                return np.inf
        else:
            t, k, tz = tz, k + sz, tz + dz
            if k < 0 or k >= nz:
                return np.inf
        if t > tb:
            return np.inf


@nb.njit(cache=True)
def _actor_hit(o, d, q, ac, aR, alo, ahi, mid, mocc, moff, mshape, mvox, tmax):
    """Aktor q'ya ilk carpma (dunya t'si; isin birim, donus dik oldugundan yerelde de ayni t) ya da inf."""
    ol = np.empty(3)
    dl = np.empty(3)
    for a in range(3):
        ol[a] = (o[0] - ac[q, 0]) * aR[q, 0, a] + (o[1] - ac[q, 1]) * aR[q, 1, a] + (o[2] - ac[q, 2]) * aR[q, 2, a]
        dl[a] = d[0] * aR[q, 0, a] + d[1] * aR[q, 1, a] + d[2] * aR[q, 2, a]
    t0, t1 = _slab(ol, dl, alo[q], ahi[q])
    t0, t1 = max(t0, 0.0), min(t1, tmax)
    if t0 > t1:
        return np.inf
    m = mid[q]
    if m < 0:
        return t0
    return _dda_dense(ol, dl, t0, t1, mocc, moff[m], mshape[m, 0], mshape[m, 1], mshape[m, 2], alo[q], mvox)


# ── pencere ve gozlemci ─────────────────────────────────────────────────────

@nb.njit(cache=True)
def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


@nb.njit(cache=True)
def _window(o, F, Rt, Up, q, ac, aR, alo, ahi, win):
    """Aktor q'nun sensor cercevesinde acisal penceresi -> win[q] = (az merkezi, az alt, az ust (merkeze gore), el alt, el ust,
    en yakin, en uzak). Gozlemci aktorun cevre kuresi icindeyse pencere tam."""
    cx = cy = cz = 0.0
    rad = 0.0
    for a in range(3):
        m = 0.5 * (alo[q, a] + ahi[q, a])
        cx += aR[q, 0, a] * m
        cy += aR[q, 1, a] * m
        cz += aR[q, 2, a] * m
        rad += (0.5 * (ahi[q, a] - alo[q, a])) ** 2
    rad = math.sqrt(rad)
    px, py, pz = ac[q, 0] + cx - o[0], ac[q, 1] + cy - o[1], ac[q, 2] + cz - o[2]
    dist = math.sqrt(px * px + py * py + pz * pz)
    x = px * F[0] + py * F[1] + pz * F[2]
    y = px * Rt[0] + py * Rt[1] + pz * Rt[2]
    azc = math.atan2(y, x)
    win[q, 0], win[q, 5], win[q, 6] = azc, max(0.0, dist - rad), dist + rad
    if dist <= rad + 0.05:
        win[q, 1], win[q, 2], win[q, 3], win[q, 4] = -math.pi, math.pi, -math.pi / 2, math.pi / 2
        return
    a0, a1, e0, e1 = np.inf, -np.inf, np.inf, -np.inf
    for c in range(8):
        lx = alo[q, 0] if c & 1 == 0 else ahi[q, 0]
        ly = alo[q, 1] if c & 2 == 0 else ahi[q, 1]
        lz = alo[q, 2] if c & 4 == 0 else ahi[q, 2]
        wx = ac[q, 0] + aR[q, 0, 0] * lx + aR[q, 0, 1] * ly + aR[q, 0, 2] * lz - o[0]
        wy = ac[q, 1] + aR[q, 1, 0] * lx + aR[q, 1, 1] * ly + aR[q, 1, 2] * lz - o[1]
        wz = ac[q, 2] + aR[q, 2, 0] * lx + aR[q, 2, 1] * ly + aR[q, 2, 2] * lz - o[2]
        sx = wx * F[0] + wy * F[1] + wz * F[2]
        sy = wx * Rt[0] + wy * Rt[1] + wz * Rt[2]
        sz = wx * Up[0] + wy * Up[1] + wz * Up[2]
        da = _wrap(math.atan2(sy, sx) - azc)
        el = math.atan2(sz, math.sqrt(sx * sx + sy * sy))
        a0, a1, e0, e1 = min(a0, da), max(a1, da), min(e0, el), max(e1, el)
    if a1 - a0 > math.pi:
        a0, a1 = -math.pi, math.pi
    win[q, 1], win[q, 2], win[q, 3], win[q, 4] = a0 - PAD, a1 + PAD, e0 - PAD, e1 + PAD


@nb.njit(cache=True)
def _overlap(win, q, t):
    if win[q, 5] >= win[t, 6]:
        return False
    if win[q, 3] > win[t, 4] or win[q, 4] < win[t, 3]:
        return False
    if win[q, 2] - win[q, 1] >= 2 * math.pi - 1e-9 or win[t, 2] - win[t, 1] >= 2 * math.pi - 1e-9:
        return True
    dlt = _wrap(win[q, 0] - win[t, 0])
    return dlt + win[q, 1] <= win[t, 2] and dlt + win[q, 2] >= win[t, 1]


MISS, VIS, OUT = -1, 0, 1           # isin sinifi: hedefe carpmiyor / gorunur / hedefe carpiyor ama gorus alani ya da menzil disi
UNK = -9                            # >= 2: engel (2 + aktor sirasi; sabit dunya: 2 + N, tek sinif)


@nb.njit(cache=True)
def _classify(o, F, Rt, Up, ka, ke, daz, dele, el0, el1, half, rng, full, t, cand, nc,
              ac, aR, alo, ahi, mid, mocc, moff, mshape, mvox, slo, sidx, sbits, shbits, sprob, svox, sB, eps, d):
    az = ka * daz
    el = el0 + ke * dele
    ca, sa, ce, se = math.cos(az), math.sin(az), math.cos(el), math.sin(el)
    for a in range(3):
        d[a] = ce * ca * F[a] + ce * sa * Rt[a] + se * Up[a]
    tt = _actor_hit(o, d, t, ac, aR, alo, ahi, mid, mocc, moff, mshape, mvox, np.inf)
    if tt == np.inf:
        return MISS
    if not (full or abs(_wrap(az)) <= half + 1e-9) or el < el0 - 1e-9 or el > el1 + 1e-9 or tt > rng:
        return OUT
    for c in range(nc):
        if _actor_hit(o, d, cand[c], ac, aR, alo, ahi, mid, mocc, moff, mshape, mvox, tt) < tt:
            return 2 + cand[c]
    ts = _static_ray(o, d, tt - eps, slo, sidx, sbits, shbits, sprob, svox, sB)
    if ts < np.inf:
        return 2 + ac.shape[0]
    return VIS


@nb.njit(cache=True)
def _beams(o, F, Rt, Up, ka0, ka1, ke0, ke1, cell, daz, dele, el0, el1, half, rng, full, t, cand, nc,
           ac, aR, alo, ahi, mid, mocc, moff, mshape, mvox, slo, sidx, sbits, shbits, sprob, svox, sB, eps):
    """Hedef t'nin penceresi (ka0..ka1 x ke0..ke1 isin) -> (gorunen, hedefe carpan) isin sayisi. Uyarlamali: pencere `cell` x `cell`
    hucrelere bolunur; dort kose isini ayni siniftaysa hucre o sinif sayilir, degilse dorde bolunur (tek isine kadar).
    cell = 1 tam izgaradir. Kacabilen: butunuyle tek bir hucrenin icinde kalan, koselere degmeyen ayrinti."""
    na, ne = ka1 - ka0 + 1, ke1 - ke0 + 1
    cell = max(1, min(cell, min(na, ne) // 4))              # hucre hedefin penceresinden kucuk: kucuk hedef koselerden kacmasin
    memo = np.full((na + 1) * (ne + 1), UNK, np.int64)        # kose isinlari komsu hucrelerle ortak (pencerenin bir otesi dahil)
    d = np.empty(3)
    nta, nte = (na + cell - 1) // cell, (ne + cell - 1) // cell
    stack = np.empty((nta * nte + 256, 4), np.int64)
    top = 0
    for i in range(nta):                                     # hucre: [a0, a1) x [e0, e1) sayilir, koseleri a0, a1, e0, e1
        for j in range(nte):
            stack[top, 0], stack[top, 1] = i * cell, min((i + 1) * cell, na)
            stack[top, 2], stack[top, 3] = j * cell, min((j + 1) * cell, ne)
            top += 1
    ns = nt = 0
    cls = np.empty(4, np.int64)
    while top > 0:
        top -= 1
        a0, a1, e0, e1 = stack[top, 0], stack[top, 1], stack[top, 2], stack[top, 3]
        for c in range(4):
            ia = a0 if c & 1 == 0 else a1
            ie = e0 if c & 2 == 0 else e1
            k = ia * (ne + 1) + ie
            if memo[k] == UNK:
                memo[k] = _classify(o, F, Rt, Up, ka0 + ia, ke0 + ie, daz, dele, el0, el1, half, rng, full, t, cand, nc,
                                    ac, aR, alo, ahi, mid, mocc, moff, mshape, mvox, slo, sidx, sbits, shbits, sprob, svox, sB, eps, d)
            cls[c] = memo[k]
        single = a1 - a0 == 1 and e1 - e0 == 1
        if single or (cls[0] == cls[1] and cls[0] == cls[2] and cls[0] == cls[3]):
            n = (a1 - a0) * (e1 - e0)
            if cls[0] != MISS:
                nt += n
            if cls[0] == VIS:
                ns += n
            continue
        am, em = (a0 + a1 + 1) // 2, (e0 + e1 + 1) // 2
        for (b0, b1) in ((a0, am), (am, a1)):
            if b0 >= b1:
                continue
            for (f0, f1) in ((e0, em), (em, e1)):
                if f0 >= f1:
                    continue
                stack[top, 0], stack[top, 1], stack[top, 2], stack[top, 3] = b0, b1, f0, f1
                top += 1
    return ns, nt


@nb.njit(cache=True)
def _observer(org, F, Rt, Up, spec, self_i, ac, aR, alo, ahi, mid, mocc, moff, mshape, mvox, slo, sidx, sbits, shbits, sprob, svox, sB, cell, eps,
              seen, tot):
    """Tek gozlemci, tek tik. org (M,3); F/Rt/Up (M,3) sensor eksenleri; spec (M,6): yari aci, menzil, el alt, el ust, yatay adim,
    dikey adim (radyan, m). -> seen, tot (M,N)."""
    M, N = org.shape[0], ac.shape[0]
    win = np.empty((N, 7))
    cand = np.empty(N, np.int64)
    for m in range(M):
        o = org[m]
        half, rng, el0, el1, daz, dele = spec[m]
        full = half >= math.pi - 1e-6
        for q in range(N):
            _window(o, F[m], Rt[m], Up[m], q, ac, aR, alo, ahi, win)
        for t in range(N):
            if t == self_i or win[t, 5] > rng:
                continue
            if win[t, 3] > el1 or win[t, 4] < el0:
                continue
            if not full and win[t, 2] - win[t, 1] < 2 * math.pi - 1e-9 and \
                    (win[t, 0] + win[t, 1] > half or win[t, 0] + win[t, 2] < -half):
                continue                                     # yari aci < 90 derece: +-180 cevresindeki pencere gorus alanina giremez
            nc = 0
            for q in range(N):
                if q != t and q != self_i and _overlap(win, q, t):
                    cand[nc] = q
                    nc += 1
            ka0 = math.ceil((win[t, 0] + win[t, 1]) / daz)
            ka1 = math.floor((win[t, 0] + win[t, 2]) / daz)
            if full and ka1 - ka0 + 1 > round(2 * math.pi / daz):
                ka1 = ka0 + int(round(2 * math.pi / daz)) - 1    # tam pencere: her yon bir kez
            ke0 = math.ceil((win[t, 3] - el0) / dele)
            ke1 = math.floor((win[t, 4] - el0) / dele)
            if ka1 < ka0 or ke1 < ke0:
                continue
            seen[m, t], tot[m, t] = _beams(o, F[m], Rt[m], Up[m], ka0, ka1, ke0, ke1, cell, daz, dele, el0, el1, half, rng, full, t,
                                           cand, nc, ac, aR, alo, ahi, mid, mocc, moff, mshape, mvox, slo, sidx, sbits, shbits, sprob, svox, sB, eps)


# ── Python tarafi ───────────────────────────────────────────────────────────

class Actors:
    """Tik basina aktor dizileri: merkez, donus, yerel AABB (model varsa modelin, yoksa kutu), model sirasi (-1 kutu)."""

    def __init__(self, centres, R, ext, type_ids, kinds, models):
        n = len(centres)
        self.c, self.R = np.ascontiguousarray(centres, float), np.ascontiguousarray(R, float)
        self.mid = np.full(n, -1, np.int64)
        self.lo, self.hi = -np.asarray(ext, float).copy(), np.asarray(ext, float).copy()
        self.missing = set()
        for q, (tid, kind) in enumerate(zip(type_ids, kinds)):
            if kind == "pedestrian":
                continue
            i = models.col.get(tid)
            if i is None:
                self.missing.add(tid)
                continue
            self.mid[q], self.lo[q], self.hi[q] = i, models.lo[i], models.hi(i)


def counts(origin, R, mount_pts, sensors, self_i, act, world, models, grid=(PROD_DAZ, PROD_DEL), cell=CELL, eps=EPS_M):
    """Tek gozlemci, tek tik -> seen, tot (M, N) int32. grid: (yatay adim, dikey adim) derece; dikey izgara sensorun el alt sinirindan."""
    org = origin + np.asarray(mount_pts, float) @ R.T
    S = rotation(0.0, 0.0, np.array([s.yaw for s in sensors]))
    A = R @ S
    daz, dele = np.radians(grid[0]), np.radians(grid[1])
    spec = np.array([(np.radians(s.half), s.range_m, np.radians(s.el[0]), np.radians(s.el[1]), daz, dele) for s in sensors])
    M, N = len(sensors), len(act.c)
    seen, tot = np.zeros((M, N), np.int32), np.zeros((M, N), np.int32)
    f = np.ascontiguousarray
    _observer(f(org), f(A[:, :, 0]), f(A[:, :, 1]), f(A[:, :, 2]), spec, self_i, act.c, act.R, f(act.lo), f(act.hi), act.mid,
              models.occ, models.off, models.shape, models.vox, *world.arrays(), cell, eps, seen, tot)
    return seen, tot


def to_n(seen, tot):
    """D yoluyla ayni olcek: 0..9 (gorunen pay x 9, gorunen varsa en az 1)."""
    n = np.where(seen > 0, np.maximum(1, np.rint(9.0 * seen / np.maximum(tot, 1))), 0)
    return n.astype(np.uint8)


def scene_actors(sc, i, models):
    live, (c, e, R) = sc.boxes(i)
    act = Actors(c, R, e, [sc.actors[a].get("type_id", "") for a in live], [sc.actors[a]["kind"] for a in live], models)
    return live, act


def scene_visibility(sc, world, models, every=1, cell=CELL):
    """visibility.scene_visibility ile ayni cikti (t, obs, tgt, n) + modeli olmayan type_id'ler."""
    T, O, G, N, miss = [], [], [], [], set()
    pole = np.array([[0.0, 0.0, RSU_HEIGHT_M]])
    for i in range(0, len(sc.ticks), every):
        live, act = scene_actors(sc, i, models)
        miss |= act.missing
        at = {int(a): j for j, a in enumerate(live)}
        for k in sc.senders:
            if k not in at:
                continue
            j = at[k]
            v = to_n(*counts(act.c[j], act.R[j], mounts(sc.ext[k]), SENSORS, j, act, world, models, cell=cell)).T
            hit = np.flatnonzero(v.any(1))
            T.append(np.full(len(hit), sc.ticks[i])); O.append(np.full(len(hit), k)); G.append(live[hit]); N.append(v[hit])
        for r, p in enumerate(sc.head["rsu"]):
            v = to_n(*counts(np.array([p["x"], p["y"], p["z"]], float), rotation(0.0, 0.0, p["yaw"]), pole, (RSU_SENSOR,), -1, act,
                             world, models, cell=cell))[0]
            hit = np.flatnonzero(v)
            n = np.zeros((len(hit), len(SENSORS)), np.uint8)
            n[:, 0] = v[hit]
            T.append(np.full(len(hit), sc.ticks[i])); O.append(np.full(len(hit), -(r + 1))); G.append(live[hit]); N.append(n)
    cat = lambda x, d: np.concatenate(x).astype(d) if x else np.empty(0, d)
    return (cat(T, np.int16), cat(O, np.int16), cat(G, np.int16),
            (np.concatenate(N) if N else np.empty((0, len(SENSORS)), np.uint8)), sorted(miss))


def load_scan(root, town, drop=(), ground=None, porous=None):
    """R/scan/<kasaba>.npz + R/scan/models.npz. Tarama yoksa acik hata. drop: engel sayilmayan etiketler (yalniz tani, S5 kapi 3).
    ground: zemin vokselleri (scan_world.GROUND_MODE varsayilan)."""
    from scan_world import Models, SparseVoxels
    p = Path(root) / "scan" / f"{town}.npz"
    if not p.exists():
        raise SystemExit(f"tarama yok: {p} (once CARLA taramasi)")
    return SparseVoxels.load(p, drop=drop, ground=ground, porous=porous), Models.load(Path(root) / "scan" / "models.npz")
