"""
Sabit dunya taramasi (S5, ucuncu gorunurluk yolu; tasarim `docs/S5_sabit_dunya.md`). Bu dosya taramanin VERI tarafi:
lidar noktalari -> voksel anahtarlari -> seyrek iki katmanli voksel dunyasi; arac modelleri -> yerel yogun izgara; iki tarama kapisi.
CARLA gerektiren tek yer `carla_*` islevleri (CARLA'da SINANMADI).

Cerceve: CARLA (sol elli; x ileri, y saga, z yukari; derece), `sensor_geom.rotation` ile ayni. Arac modeli, aktorun KUTU MERKEZINE
gore yerel cercevede tutulur (`sensor_scene.Scene.boxes` merkezleriyle ayni nokta).

  python scripts/scan_world.py info --scan R/scan                     # taranmis kasabalar ve modeller
  python scripts/scan_world.py holdout --scan R/scan --town Town04     # tarama kapisi 1 (disarida birakilan konumlar)

Dosyalar: `scan/<kasaba>.npz` (keys int32 (K,3), tag uint8 (K,), vox, poses (P,3), held (H,) bekletilen konum sirasi,
held_o/held_p: bekletilen konumlarin isin baslangici ve donen noktasi), `scan/models.npz` (type_id, occ duz uint8, off, shape, lo, vox,
fit: modelin kutuya sigma payi).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ckpt import atomic_write                                                     # noqa: E402
from sensor_geom import rotation                                                  # noqa: E402

VOX, BLOCK, MODEL_VOX = 0.1, 16, 0.1          # m; blok 16^3 voksel (1.6 m); 0.1 S5 bolum 8 ile secildi (ilk kapi 0.2)
DYNAMIC_TAGS = (12, 13, 14, 15, 16, 18, 19)   # 0.9.15; aktorsuz taramada park etmis araclar da 14-16 tasir ve KALIR (sabittir)
HOLD_EVERY = 10                               # her 10. tarama konumu bekletilir (kapi 1)
HOLD_TOL_M = 0.5
GATE_LEAK, GATE_FIT = 0.02, 0.95              # tarama kapilari, taramadan once sabit (S5 bolum 4)
GROUND_TAGS = (1, 2, 10, 24, 25)              # 0.9.15: yol, kaldirim, arazi, yol cizgisi, zemin
THIN_TAGS, VEG_TAGS = (5, 6, 7, 8, 28), (9,)   # cit, direk, isik, levha, bariyer / bitki
POROUS = (1.0, 0.6)                           # (ince, bitki) voksel basina durdurma olasiligi; s5_tune ile secildi (S5 bolum 8; ilk kapi 1.0,1.0)
GROUND_MODE = "voxel"                         # "voxel": zemin de tam voksel (ilk kapi kosusu). "surface": S5 bolum 8 (kapi 3 RET tanisi)


# ── voksel anahtarlari ──────────────────────────────────────────────────────

def voxel_keys(points, vox=VOX):
    return np.floor(np.asarray(points, float) / vox).astype(np.int64)


def merge_keys(keys, tags):
    """Tekrarlari at. Ayni voksele birden cok etiket duserse en kucugu kalir (tanisal; engel karari etiketten bagimsiz)."""
    if not len(keys):
        return np.empty((0, 3), np.int32), np.empty(0, np.uint8)
    keys, tags = np.asarray(keys, np.int64), np.asarray(tags, np.int64)
    o = np.lexsort((tags, keys[:, 2], keys[:, 1], keys[:, 0]))
    k, t = keys[o], tags[o]
    first = np.ones(len(k), bool)
    first[1:] = (k[1:] != k[:-1]).any(1)
    return k[first].astype(np.int32), t[first].astype(np.uint8)


def ground_surface(keys, tags, ground_tags=GROUND_TAGS):
    """S5 bolum 8: zemin vokselinin kalinligi yatik isini erken durdurur (kapi 1 "erken", kapi 3 uzak duyarlilik). Zemin etiketli
    voksel, sutununda (ayni x, y) hemen ustunde dolu voksel varsa tam kalir (yuzeyin altinda). Ustu bos ve hemen altinda zemin varsa
    noktalar iki voksele bolunmustur, yuzey aradaki sinirdadir: atilir (alttaki tam voksel engeller). Ustu ve alti bossa yuzey voksel
    icindedir, tahmini orta yukseklik: yari voksel. -> (keep, half) bool."""
    keys = np.asarray(keys, np.int64).reshape(-1, 3)
    g = np.isin(np.asarray(tags), ground_tags)
    enc = lambda q: (q[:, 0] << 42) ^ ((q[:, 1] & 0x1FFFFF) << 21) ^ (q[:, 2] & 0x1FFFFF)
    allk = np.sort(enc(keys))
    gk = np.sort(enc(keys[g]))
    has = lambda arr, q: (lambda e, i: (i < len(arr)) & (arr[np.minimum(i, len(arr) - 1)] == e))(enc(q), np.searchsorted(arr, enc(q)))
    up, dn = keys + (0, 0, 1), keys - (0, 0, 1)
    above, below = has(allk, up), has(gk, dn)
    keep = ~g | above | ~below
    half = g & ~above & ~below
    return keep, half


class Accumulator:
    """Tarama konumlarindan gelen noktalari biriktirir; her `flush_at` noktada tekrar atar (bellek sinirli kalir)."""

    def __init__(self, vox=VOX, flush_at=5_000_000):
        self.vox, self.flush_at = vox, flush_at
        self.keys, self.tags, self.n = [np.empty((0, 3), np.int32)], [np.empty(0, np.uint8)], 0
        self.poses, self.held, self.held_o, self.held_p = [], [], [], []

    def add(self, origin, points, tags, hold=False):
        """origin (3,) sensor konumu, points (N,3) DUNYA cercevesinde. hold: konum dunyaya girmez, kapi 1 icin saklanir."""
        self.poses.append(np.asarray(origin, float))
        if hold:
            self.held.append(len(self.poses) - 1)
            self.held_o.append(np.repeat(np.asarray(origin, float)[None], len(points), 0))
            self.held_p.append(np.asarray(points, float))
            return
        self.keys.append(voxel_keys(points, self.vox).astype(np.int32))
        self.tags.append(np.asarray(tags, np.uint8))
        self.n += len(points)
        if self.n >= self.flush_at:
            self._flush()

    def _flush(self):
        k, t = merge_keys(np.concatenate(self.keys), np.concatenate(self.tags))
        self.keys, self.tags, self.n = [k], [t], 0

    def save(self, path, meta=None):
        self._flush()
        cat = lambda x, s: np.concatenate(x) if x else np.empty(s)
        arr = dict(keys=self.keys[0], tag=self.tags[0], vox=np.float64(self.vox), poses=np.array(self.poses).reshape(-1, 3),
                   held=np.array(self.held, np.int64), held_o=cat(self.held_o, (0, 3)), held_p=cat(self.held_p, (0, 3)),
                   meta=json.dumps(meta or {}))
        atomic_write(Path(path), lambda w: np.savez_compressed(w, **arr))


# ── seyrek voksel dunyasi ───────────────────────────────────────────────────

class SparseVoxels:
    """Iki katman: kaba izgara (blok basina -1 ya da havuz sirasi) + bit havuzu bits[b, z, y] (x biti, uint16).
    Blok kenari BLOCK voksel. Bos bloklar havuzda yer tutmaz."""

    def __init__(self, keys, vox=VOX, block=BLOCK, half=None, thin=None, veg=None, porous=None):
        """half: anahtarlarla ayni uzunlukta bool; yari voksel (isin yalniz orta yuksekligin altinda engellenir; zemin yuzeyi)."""
        assert block <= 16
        keys = np.asarray(keys, np.int64).reshape(-1, 3)
        self.vox, self.B = float(vox), int(block)
        if not len(keys):
            keys = np.zeros((0, 3), np.int64)
            self.lo, self.index = np.zeros(3, np.int64), np.full((1, 1, 1), -1, np.int32)
            self.bits = np.zeros((1, block, block), np.uint16)
            self.hbits = np.zeros((3, 1, block, block), np.uint16)
            self.prob = np.asarray(POROUS if porous is None else porous, float)
            return
        bk = np.floor_divide(keys, block)
        self.lo = bk.min(0)
        shape = bk.max(0) - self.lo + 1
        flat = np.ravel_multi_index((bk - self.lo).T, shape)
        ub, inv = np.unique(flat, return_inverse=True)
        self.index = np.full(int(np.prod(shape)), -1, np.int32)
        self.index[ub] = np.arange(len(ub), dtype=np.int32)
        self.index = self.index.reshape(tuple(shape))
        loc = keys - bk * block
        bits = np.zeros((len(ub), block, block), np.uint16)
        np.bitwise_or.at(bits, (inv, loc[:, 2], loc[:, 1]), (np.uint16(1) << loc[:, 0].astype(np.uint16)))
        self.bits = bits
        self.prob = np.asarray(POROUS if porous is None else porous, float)
        layers = (half, thin if self.prob[0] < 1 else None, veg if self.prob[1] < 1 else None)
        used = any(m is not None and np.any(m) for m in layers)
        self.hbits = np.zeros((3,) + (bits.shape if used else (1, block, block)), np.uint16)   # kullanilmiyorsa yer tutmaz
        for g, m in enumerate(layers if used else ()):
            if m is not None and np.any(m):
                h = np.asarray(m, bool)
                np.bitwise_or.at(self.hbits[g], (inv[h], loc[h, 2], loc[h, 1]), (np.uint16(1) << loc[h, 0].astype(np.uint16)))

    @classmethod
    def load(cls, path, tags=None, drop=(), ground=None, porous=None):
        """tags: yalniz bu etiketler; drop: bu etiketler atilir (or. bitki tanisi). ground: GROUND_MODE (None = varsayilan)."""
        with np.load(path) as z:
            k, t, v = z["keys"], z["tag"], float(z["vox"])
        keep = np.ones(len(k), bool)
        if tags is not None:
            keep &= np.isin(t, tags)
        if len(drop):
            keep &= ~np.isin(t, drop)
        k, t = k[keep], t[keep]
        half = None
        if (ground or GROUND_MODE) != "voxel":
            keep, half = ground_surface(k, t)
            k, t, half = k[keep], t[keep], half[keep]
        return cls(k, v, half=half, thin=np.isin(t, THIN_TAGS), veg=np.isin(t, VEG_TAGS), porous=porous)

    def occupied(self, p):
        """Nokta(lar) dolu voksel icinde mi (test ve tani icin; hizli yol numba'da)."""
        k = voxel_keys(np.atleast_2d(p), self.vox)
        bk = np.floor_divide(k, self.B) - self.lo
        ok = ((bk >= 0) & (bk < self.index.shape)).all(1)
        out = np.zeros(len(k), bool)
        b = np.full(len(k), -1)
        b[ok] = self.index[tuple(bk[ok].T)]
        m = b >= 0
        loc = k[m] - (bk[m] + self.lo) * self.B
        out[m] = (self.bits[b[m], loc[:, 2], loc[:, 1]] >> loc[:, 0].astype(np.uint16)) & 1 == 1
        return out

    def arrays(self):
        return self.lo, self.index, self.bits, self.hbits, self.prob, self.vox, self.B

    @property
    def nbytes(self):
        return self.index.nbytes + self.bits.nbytes + self.hbits.nbytes


# ── arac modelleri ──────────────────────────────────────────────────────────

def model_grid(local_pts, vox=MODEL_VOX):
    """Kutu merkezine gore yerel noktalar -> (occ uint8 (nx,ny,nz), lo (3,) izgaranin alt kosesi)."""
    k = voxel_keys(local_pts, vox)
    lo = k.min(0)
    occ = np.zeros(tuple(k.max(0) - lo + 1), np.uint8)
    occ[tuple((k - lo).T)] = 1
    return occ, lo * vox


def model_fit(local_pts, ext, pad=0.3):
    """Kapi 2: model noktalarinin kutuya (pay ile) sigma payi. Cerceve ya da kutu ofseti yanlissa dusuk cikar."""
    return float((np.abs(local_pts) <= np.asarray(ext) + pad).all(1).mean()) if len(local_pts) else 0.0


class Models:
    """type_id -> yogun izgara. Numba icin duz dizi: occ (toplam,), off (K,), shape (K,3), lo (K,3)."""

    def __init__(self, grids=None, vox=MODEL_VOX, fit=None):
        self.vox, self.names, self.fit = float(vox), [], dict(fit or {})
        occ, off, shape, lo, o = [], [], [], [], 0
        for name, (g, l) in (grids or {}).items():
            self.names.append(name)
            occ.append(g.ravel())
            off.append(o)
            shape.append(g.shape)
            lo.append(l)
            o += g.size
        self.occ = np.concatenate(occ).astype(np.uint8) if occ else np.zeros(1, np.uint8)
        self.off = np.array(off, np.int64)
        self.shape = np.array(shape, np.int64).reshape(-1, 3)
        self.lo = np.array(lo, float).reshape(-1, 3)
        self.col = {n: i for i, n in enumerate(self.names)}

    def hi(self, i):
        return self.lo[i] + self.shape[i] * self.vox

    def save(self, path):
        arr = dict(type_id=np.array(self.names), occ=self.occ, off=self.off, shape=self.shape, lo=self.lo, vox=np.float64(self.vox),
                   fit=json.dumps(self.fit))
        atomic_write(Path(path), lambda w: np.savez_compressed(w, **arr))

    @classmethod
    def load(cls, path):
        m = cls()
        if not Path(path).exists():
            return m
        with np.load(path) as z:
            m.names = [str(x) for x in z["type_id"]]
            m.occ, m.off, m.shape, m.lo, m.vox = z["occ"], z["off"], z["shape"], z["lo"], float(z["vox"])
            m.fit = json.loads(str(z["fit"]))
        m.col = {n: i for i, n in enumerate(m.names)}
        return m


# ── tarama kapisi 1: bekletilen konumlar ────────────────────────────────────

def holdout_check(world, held_o, held_p, tol=HOLD_TOL_M):
    """Bekletilen konumun her donen noktasi icin dunyada ilk carpma uzakligi t, olculen r. -> (erken, sizinti, uyusan) paylari.
    sizinti: carpma yok ya da t > r + tol (tarama eksik, isin dunyadan geciyor) -> KAPI. erken: t < r - tol; yalniz bilgi: yuzeye yatik
    gelen isin voksel kalinligi yuzunden erken carpar (zemin), etkisi kapi 3'te (referansla uyusma) gorulur."""
    from scan_visibility import first_static
    if not len(held_p):
        return dict(n=0, early=np.nan, leak=np.nan, ok=np.nan)
    d = held_p - held_o
    r = np.linalg.norm(d, axis=1)
    t = first_static(world, held_o, d / r[:, None], r + 2 * tol)
    early, leak = t < r - tol, t > r + tol
    return dict(n=len(r), early=float(early.mean()), leak=float(leak.mean()), ok=float((~early & ~leak).mean()))


# ── tarama konumlari ────────────────────────────────────────────────────────

def scan_poses(waypoints, spacing=10.0, heights=(1.0, 1.9, 2.6, 6.0)):
    """Yol noktalari (W,3) -> tarama konumlari: aralarinda en az `spacing` m olacak sekilde seyreltilir, her birine yukseklikler eklenir.
    Gozlemcilerin montaj noktalari 0.4-2.4 m, RSU 6 m; gorunurlugu belirleyen yuzeyler bu konumlardan gorulen yuzeylerdir."""
    w = np.asarray(waypoints, float).reshape(-1, 3)
    keep = []
    cell = {}
    for i, p in enumerate(w):
        c = tuple(np.floor(p[:2] / spacing).astype(int))
        near = [cell[(c[0] + a, c[1] + b)] for a in (-1, 0, 1) for b in (-1, 0, 1) if (c[0] + a, c[1] + b) in cell]
        if all(np.linalg.norm(w[j, :2] - p[:2]) >= spacing for js in near for j in js):
            keep.append(i)
            cell.setdefault(c, []).append(i)
    return np.array([w[i] + (0, 0, h) for i in keep for h in heights]).reshape(-1, 3)


# ── CARLA (SINANMADI) ─────────────────────────

def lidar_points(raw):
    """Anlamsal lidar ham tamponu -> (noktalar (N,3) sensor cercevesinde, idx (N,), tag (N,))."""
    a = np.frombuffer(raw, dtype=np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4"), ("cos", "f4"), ("idx", "u4"), ("tag", "u4")]))
    return np.stack([a["x"], a["y"], a["z"]], 1).astype(float), a["idx"].astype(np.int64), a["tag"].astype(np.int64)


def to_world(pts, loc, rot):
    """Sensor cercevesi -> dunya. loc (3,), rot (roll, pitch, yaw) derece. CARLA'nin nokta cercevesi kapi 2 ile dogrulanir."""
    return np.asarray(loc, float) + pts @ rotation(*rot).T


def to_local(pts, centre, R):
    """Dunya -> kutu merkezli yerel cerceve."""
    return (np.asarray(pts, float) - centre) @ R


SCAN_LIDAR = {"channels": 128, "upper_fov": 15.0, "lower_fov": -35.0, "range": 150.0, "rotation_frequency": 10.0,
              "points_per_second": 128 * 1800 * 10}          # 0.2 derece yatay adim; VARSAYIM


def carla_scan_town(client, carla, town, out, spacing=10.0, ticks_per_pose=2, log=print, vox=VOX):
    """Aktorsuz kasabada tarama. Her HOLD_EVERY'inci konum bekletilir (kapi 1). Yazar: out/<town>.npz."""
    world = client.load_world(town)
    s = world.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = True, 0.1
    world.apply_settings(s)
    wp = np.array([[w.transform.location.x, w.transform.location.y, w.transform.location.z]
                   for w in world.get_map().generate_waypoints(spacing / 2)])
    poses = scan_poses(wp, spacing)
    bp = world.get_blueprint_library().find("sensor.lidar.ray_cast_semantic")
    for k, v in SCAN_LIDAR.items():
        bp.set_attribute(k, str(v))
    acc, got = Accumulator(vox=vox), []
    lidar = world.spawn_actor(bp, carla.Transform(carla.Location(*map(float, poses[0]))))
    lidar.listen(got.append)
    try:
        for i, p in enumerate(poses):
            lidar.set_transform(carla.Transform(carla.Location(*map(float, p))))
            world.tick()
            got.clear()
            for _ in range(ticks_per_pose):
                world.tick()
            pts, idx, tag = [], [], []
            for m in got:
                q, a, t = lidar_points(m.raw_data)
                tr = m.transform
                pts.append(to_world(q, (tr.location.x, tr.location.y, tr.location.z), (tr.rotation.roll, tr.rotation.pitch, tr.rotation.yaw)))
                tag.append(t)
            if pts:
                acc.add(p, np.concatenate(pts), np.concatenate(tag), hold=(i % HOLD_EVERY == HOLD_EVERY - 1))
            if i % 200 == 0:
                log(f"{town}: konum {i}/{len(poses)}")
    finally:
        lidar.destroy()
    acc.save(Path(out) / f"{town}.npz", {"town": town, "spacing": spacing, "lidar": SCAN_LIDAR, "vox": vox})


def carla_scan_models(client, carla, type_ids, out, radius=7.0, heights=(0.5, 1.5, 2.5, 4.0), n_az=12, log=print):
    """Her arac planini bos bir yerde fiziksiz yaratir, cevresinden tarar; yalniz o aktorun noktalari (idx) kutu cercevesine gecer."""
    world = client.get_world()
    lib = world.get_blueprint_library()
    bp = lib.find("sensor.lidar.ray_cast_semantic")
    for k, v in SCAN_LIDAR.items():
        bp.set_attribute(k, str(v))
    bp.set_attribute("range", "20")
    grids, fit = {}, {}
    base = carla.Location(0.0, 0.0, 300.0)                   # haritanin ustu: baska yuzey yok (VARSAYIM; kapi 2 denetler)
    for tid in type_ids:
        v = world.spawn_actor(lib.find(tid), carla.Transform(base))
        v.set_simulate_physics(False)
        lidar = world.spawn_actor(bp, carla.Transform(base))
        got, pts = [], []
        lidar.listen(got.append)
        try:
            world.tick()
            vt, bb = v.get_transform(), v.bounding_box
            R = rotation(vt.rotation.roll, vt.rotation.pitch, vt.rotation.yaw)
            centre = np.array([vt.location.x, vt.location.y, vt.location.z]) + R @ np.array([bb.location.x, bb.location.y, bb.location.z])
            for h in heights:
                for a in np.linspace(0, 2 * np.pi, n_az, endpoint=False):
                    o = centre + (radius * np.cos(a), radius * np.sin(a), h - bb.extent.z)
                    lidar.set_transform(carla.Transform(carla.Location(*map(float, o))))
                    world.tick()
                    got.clear()
                    world.tick()
                    for m in got:
                        q, idx, _ = lidar_points(m.raw_data)
                        tr = m.transform
                        w = to_world(q[idx == v.id], (tr.location.x, tr.location.y, tr.location.z),
                                     (tr.rotation.roll, tr.rotation.pitch, tr.rotation.yaw))
                        pts.append(to_local(w, centre, R))
        finally:
            lidar.destroy()
            v.destroy()
        loc = np.concatenate(pts) if pts else np.empty((0, 3))
        fit[tid] = model_fit(loc, (bb.extent.x, bb.extent.y, bb.extent.z))
        if len(loc):
            grids[tid] = model_grid(loc)
        log(f"{tid}: {len(loc)} nokta, kutuya sigan {fit[tid]:.3f}")
    Models(grids, fit=fit).save(Path(out) / "models.npz")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("info")
    h = sub.add_parser("holdout")
    h.add_argument("--town", required=True)
    for q in (i, h):
        q.add_argument("--scan", type=Path, required=True)
    h.add_argument("--ground", choices=("voxel", "surface"), help=f"zemin modu (varsayilan {GROUND_MODE})")
    i.add_argument("--scenes-root", type=Path, help="kapi 2 metni: yalniz bu kokteki sahnelerde gecen arac turleri (S5 bolum 4)")
    a = p.parse_args(argv)
    if a.cmd == "info":
        for f in sorted(a.scan.glob("*.npz")):
            if f.name == "models.npz":
                m = Models.load(f)
                bad = {k: v for k, v in m.fit.items() if v < GATE_FIT}
                print(f"modeller: {len(m.names)}, kutuya sigma < {GATE_FIT}: {bad or 'yok'}")
                if a.scenes_root:
                    from sensor_scene import read_header
                    used = {x.get("type_id", "") for s in sorted((a.scenes_root / "scene").glob("*.scene.jsonl.xz"))
                            for x in read_header(s)["actors"] if x["kind"] != "pedestrian"}
                    nomodel = sorted(used - set(m.fit))
                    bad_used = {k: v for k, v in bad.items() if k in used}
                    print(f"kapi 2 (sahnelerde gecen {len(used)} arac turu): sigmayan {bad_used or 'yok'}, modelsiz {nomodel or 'yok'} -> "
                          f"{'KABUL' if not bad_used and not nomodel else 'RET'}")
                continue
            with np.load(f) as z:
                print(f"{f.stem}: {len(z['keys'])} voksel, {len(z['poses'])} konum ({len(z['held'])} bekletilen)")
        return
    w = SparseVoxels.load(a.scan / f"{a.town}.npz", ground=a.ground)
    with np.load(a.scan / f"{a.town}.npz") as z:
        r = holdout_check(w, z["held_o"], z["held_p"])
    print(f"{a.town}: {r['n']} nokta; sizinti {r['leak']:.4f} (kapi <= {GATE_LEAK}), erken {r['early']:.4f} (bilgi)")
    sys.exit(0 if r["n"] and r["leak"] <= GATE_LEAK else 1)


if __name__ == "__main__":
    main()
