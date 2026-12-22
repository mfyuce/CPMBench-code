"""
Gorunurlugun C yolu (S2a bolum 2-3): isinlar CARLA sunucusuna sorulur. CARLA gerektirmeyen cekirdek burada ve testli;
cagri `sensor_scene_gen.py --ref --rays cast,project` icinden. 16 Ara denemesi RET (sure); yeni kosu ONAY ister (docs/S2_on_deney.md).

Her (gozlemci, montaj, hedef) icin menzil ve acidaki 9 ornek noktaya birer isin; isin gozlemcinin kendi kutusundan CIKTIGI yerde baslar
(kendi govdesi engel degil, D ile ayni), hedef kutusuna GIRDIGI yerde biter; arada carpilan her sey engeldir. Aday elemede arac kutulari KULLANILMAZ:
kutular elemede kalirsa `radar_front` duyarliligi en cok 0.86 olur (results/s2/c_tavan.csv), olcut bastan tutmaz.

Iki sorgu (CARLA 0.9.15 kaynagi, RayTracer.cpp). IKISI DE BASIT carpisma sekline bakar, ucgen geometriye degil; referans lidar ucgene bakar:
  cast     World.cast_ray       OverlapChannel: yol boyunca her sey, tetik hacimleri dahil (etiketsiz; sayilmaz)
  project  World.project_point  SensorTrace (lidarin kanali), ilk carpisma
Yayada carpisma kapaliysa (AI denetleyicisi kapatir) yaya ENGEL olamaz; hedef olarak sorun yok.

  python scripts/ray_visibility.py budget --root R        # sure olcutu: 648 sahne, 900 tik, tek sunucu <= 30 saat
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sensor_geom import RSU_HEIGHT_M, RSU_SENSOR, SAMPLES, SENSORS, boxes_from_pose, mounts, rotation, sample_points, visible_mask  # noqa: E402

METHODS = ("cast", "project")
TOL_M = 0.1                              # hedef kutusu bu kadar sisirilir: govdesi kutudan tasan hedef kendini ortmesin
EPS_M = 0.01                             # bundan yakin carpisma = isin bir seklin icinde basliyor; engel sayilmaz, sayilir
SCENES, TICKS, LIMIT_H = 648, 900, 30.0  # sonuctan once sabit (S2a bolum 3, sira 3)


def crossing(o, pts, box, tol=TOL_M):
    """o (3,), pts (P,3): o -> nokta dogru parcasinin (sisirilmis) kutuya (giris, cikis) uzakliklari; kesismiyorsa (parca boyu, 0)."""
    c, e, R = box
    d = pts - o
    L = np.linalg.norm(d, axis=1)
    a, b, e = (o - c) @ R, d @ R, np.asarray(e) + tol
    b = np.where(np.abs(b) < 1e-12, 1e-12, b)
    t1, t2 = (-e - a) / b, (e - a) / b
    lo, hi = np.minimum(t1, t2).max(1).clip(0, 1), np.maximum(t1, t2).min(1).clip(0, 1)
    miss = lo >= hi
    return np.where(miss, 1.0, lo) * L, np.where(miss, 0.0, hi) * L


def live_boxes(rows, col, bb, ext):
    """Tik kaydinin "a" satirlari -> (aktor siralari, (merkez, yari olcu, R))."""
    p = np.array([r[1:7] for r in rows], float).reshape(-1, 6)
    k = np.array([col[r[0]] for r in rows], int)
    return k, boxes_from_pose(p[:, :3], p[:, 3:6], bb[k], ext[k])


class Caster:
    """Sunucuya tek isin sorar. world: carla.World (testte sahte); loc/vec: carla.Location / Vector3D; none: etiketsiz etiketin degeri."""

    def __init__(self, world, loc, vec, none, method):
        if method not in METHODS:
            raise ValueError(method)
        self.w, self.loc, self.vec, self.none, self.method = world, loc, vec, none, method
        self.calls = self.unlabelled = self.inside = 0
        self.seconds = 0.0

    def blocked(self, o, u, dist):
        """o'dan u (birim) yonunde dist metre icinde engel var mi."""
        self.calls += 1
        a = self.loc(float(o[0]), float(o[1]), float(o[2]))
        if self.method == "cast":
            hits = self.w.cast_ray(a, self.loc(*(float(x) for x in o + u * dist)))
        else:
            h = self.w.project_point(a, self.vec(*(float(x) for x in u)), float(dist))
            hits = [] if h is None else [h]
        hit = False
        for h in hits:
            if self.method == "cast" and h.label == self.none:
                self.unlabelled += 1
                continue
            p = h.location
            if (p.x - o[0]) ** 2 + (p.y - o[1]) ** 2 + (p.z - o[2]) ** 2 <= EPS_M ** 2:
                self.inside += 1
                continue
            hit = True
        return hit

    def counts(self, org, mask, dyn, j=-1):
        """org (M,3) montaj noktalari, mask (M,T,P) aday ornekler, j: gozlemcinin kutu sirasi (RSU: -1) -> uint8 (M,T) gorunen ornek."""
        out = np.zeros(mask.shape[:2], np.uint8)
        pts = sample_points(dyn, SAMPLES)
        t0 = time.perf_counter()
        for m, t in np.argwhere(mask.any(-1)):
            p = np.flatnonzero(mask[m, t])
            q = pts[t, p]
            d = q - org[m]
            u = d / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
            end = crossing(org[m], q, tuple(x[t] for x in dyn))[0]
            start = crossing(org[m], q, tuple(x[j] for x in dyn))[1] if j >= 0 else np.zeros(len(p))
            out[m, t] = sum(end[i] - start[i] <= EPS_M or not self.blocked(org[m] + u[i] * start[i], u[i], end[i] - start[i])
                            for i in range(len(p)))
        self.seconds += time.perf_counter() - t0
        return out


def candidates(dyn, j, extent, sensors):
    """Arac gozlemci: (montaj noktalari (M,3), aday maskesi (M,T,P)); yalniz menzil ve aci."""
    M = mounts(extent)
    return dyn[0][j] + M @ dyn[2][j].T, visible_mask(dyn[0][j], dyn[2][j], M, sensors, j, dyn, dyn_block=False)


def production_rays(live, dyn, ext, senders, rsu):
    """Uretimde bu tikte atilacak isin sayisi: butun gonderenler + RSU, uretim menzilleri."""
    at, n = {int(a): j for j, a in enumerate(live)}, 0
    for k in senders:
        if k in at:
            n += int(candidates(dyn, at[k], ext[k], SENSORS)[1].sum())
    pole = np.array([[0.0, 0.0, RSU_HEIGHT_M]])
    for p in rsu:
        n += int(visible_mask(np.array([p["x"], p["y"], p["z"]]), rotation(0.0, 0.0, p["yaw"]), pole, (RSU_SENSOR,), -1, dyn,
                              dyn_block=False).sum())
    return n


def ref_sensors():
    """Referans lidarla ayni aci ve menzil: karsilastirma bununla yapilir."""
    from sensor_scene_gen import REF_EL
    return [s._replace(el=REF_EL, range_m=min(s.range_m, 150.0)) for s in SENSORS]


class Recorder:
    """On deney: referans karelerinde cekirdek gozlemcilerin isinlari + sure olcumu."""

    def __init__(self, casters, meta, observers, senders, rsu):
        self.casters, self.observers, self.senders, self.rsu = casters, observers, senders, rsu
        self.col = {a["id"]: k for k, a in enumerate(meta)}
        self.bb, self.ext = (np.array([a[x] for a in meta], float) for x in ("bb", "ext"))
        self.sens = ref_sensors()
        self.rows = {c.method: [] for c in casters}
        self.prod, self.plain_ticks = [], []

    def tick(self, frame, pose):
        live, dyn = live_boxes(pose, self.col, self.bb, self.ext)
        self.prod.append(production_rays(live, dyn, self.ext, self.senders, self.rsu))
        at = {int(a): j for j, a in enumerate(live)}
        for k in self.observers:
            if k not in at:
                continue
            org, mask = candidates(dyn, at[k], self.ext[k], self.sens)
            for c in self.casters:
                v = c.counts(org, mask, dyn, at[k]).T
                self.rows[c.method] += [(frame, k, int(a), *n) for a, n in zip(live, v) if a != k]

    def arrays(self, overhead_s):
        out = {"prod_rays": np.array(self.prod), "plain_tick_s": np.array(self.plain_ticks), "overhead_s": np.array(overhead_s)}
        for c in self.casters:
            out[c.method] = np.array(self.rows[c.method], np.int64).reshape(-1, 3 + len(SENSORS))
            out[f"{c.method}_stat"] = np.array([c.calls, c.seconds, c.unlabelled, c.inside], float)
        return out


def load_rays(path, method):
    """(kare, gozlemci sirasi) -> {hedef sirasi: (12,) gorunen ornek sayisi}; gorunmeyenler de vardir (0)."""
    out = {}
    with np.load(path) as z:
        if method not in z.files:
            raise SystemExit(f"{path}: '{method}' isinlari yok")
        for r in z[method]:
            out.setdefault((int(r[0]), int(r[1])), {})[int(r[2])] = r[3:]
    return out


def hours(rays_per_tick, s_per_ray, tick_s, overhead_s, every=1):
    """Tam uretim suresi (saat), tek sunucu. every: isinlar kac tikte bir."""
    return SCENES * (TICKS * (tick_s + rays_per_tick * s_per_ray / every) + overhead_s) / 3600.0


def budget(files):
    """-> yontem basina satir. Karar YALNIZ every=1 (tasarimdaki 10 Hz); seyrek isin ayri bir karardir, burada bilgi."""
    Z = [dict(np.load(f)) for f in files]
    rays = float(np.mean(np.concatenate([z["prod_rays"] for z in Z])))
    tick = float(np.median(np.concatenate([z["plain_tick_s"] for z in Z])))
    over = float(np.mean([z["overhead_s"] for z in Z]))
    rows = []
    for m in METHODS:
        st = [z[f"{m}_stat"] for z in Z if f"{m}_stat" in z]
        if not st or sum(s[0] for s in st) == 0:
            continue
        calls, sec, nolab, inside = np.sum(st, axis=0)
        c = sec / calls
        rows.append({"method": m, "calls": int(calls), "us_per_ray": round(1e6 * c, 1), "rays_per_tick": round(rays), "tick_s": round(tick, 4),
                     **{f"hours_{k}": round(hours(rays, c, tick, over, k), 1) for k in (1, 2, 5, 10)},
                     "unlabelled_per_ray": round(nolab / calls, 3), "start_inside": round(inside / calls, 4),
                     "ok": hours(rays, c, tick, over) <= LIMIT_H})
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    b = p.add_subparsers(dest="cmd", required=True).add_parser("budget")
    b.add_argument("--root", type=Path, required=True)
    a = p.parse_args(argv)
    files = sorted((a.root / "ray").glob("*.npz"))
    rows = budget(files) if files else []
    if not rows:
        sys.exit("isin kaydi yok")
    for r in rows:
        print(r)
        print(f"{'KABUL' if r['ok'] else 'RET'}: C yolu ({r['method']}) sure olcutu, {r['hours_1']} saat / {LIMIT_H:g}")
    if not any(r["ok"] for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
