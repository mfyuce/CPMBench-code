"""
Sensor deneyi sahne ureticisi (S1f, S2a): CARLA yalniz hareketi yazar, sensor takilmaz. Bicim: sensor_scene.py.

Sahne: 38 arac (hepsi CPM gonderebilir; rank 0-7 cekirdek), 3 motosikletli, 3 bisikletli, 20 yaya, kavsaklarda RSU noktasi.
Kosu ONAYI GEREKIR (karar S1). Sunucu ve harita carla_docker/carla_up.sh ile acilir; her sahne ayri surecte kosar, biten atlanir.

  python scripts/sensor_scene_gen.py --root R --town Town05 --offset 0 --count 2 --port 2000 --tm-port 8000 [--ref] [--ref-camera] [--rays cast,project]

--rays (yalniz --ref ile): ayni karelerde C yolunun isinlari -> ray/<sid>.npz (ray_visibility.py)
--ref (yalniz on deney): 8 cekirdek aracta, 12 montaj noktasinda, saniyede bir yogun semantik lidar taramasi -> ref/<sid>.ref.jsonl.xz
"""
import argparse
import math
import os
import multiprocessing as mp
import queue
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ckpt import atomic_write                                                     # noqa: E402
from sensor_scene import scene_path, write_jsonl_xz                               # noqa: E402

DT = 0.1
DURATION_S, WARMUP_TICKS = 90, 20                 # isinma kaydedilmez: araclar yere oturur, yayalar yurumeye baslar
N_CARS, N_CORE, N_MOTO, N_BIKE, N_PED = 38, 8, 3, 3, 20
PATH_STEP_M, PATH_STEPS = 5.0, 40                 # arac basina ~200 m ongorulen guzergah
PED_NEAR_M, RSU_NEAR_M, RSU_MAX = 25.0, 40.0, 4   # VARSAYIM
BICYCLES = ("vehicle.bh.crossbike", "vehicle.diamondback.century", "vehicle.gazelle.omafiets")
BIKE_KMH = (12.0, 20.0)                           # VARSAYIM
REF_EL, REF_CH, REF_DEG, REF_PERIOD = (-12.0, 8.0), 80, 0.2, 1.0
SEG_TAGS = {12: "pedestrian", 13: "rider", 14: "car", 15: "truck", 16: "bus", 18: "motorcycle", 19: "bicycle"}      # 0.9.15
REF_MIN_COV = 0.8                                 # ortanca; tek satir esigi (0.5) visibility.compare_scene'de


# ── CARLA gerektirmeyen kisim (testli) ──────────────────────────────────────

def r3(v):
    return round(float(v), 3)


def kind_of(type_id, wheels):
    if type_id.startswith("walker."):
        return "pedestrian"
    if type_id in BICYCLES:
        return "bicycle"
    return "motorcycle" if int(wheels) == 2 else "vehicle"


def pose_row(actor_id, snap):
    t, v, w = snap.get_transform(), snap.get_velocity(), snap.get_angular_velocity()
    l, r = t.location, t.rotation
    return [actor_id] + [r3(x) for x in (l.x, l.y, l.z, r.roll, r.pitch, r.yaw, v.x, v.y, v.z, w.x, w.y, w.z)]


def control_row(actor):
    c = actor.get_control()
    return [actor.id, r3(c.throttle), r3(c.brake), int(c.hand_brake), r3(c.steer), int(c.gear), int(c.reverse), int(actor.get_light_state())]


def near_path(points, path, radius):
    """points (N,2) icinden path'e (M,2) en cok radius uzakta olanlarin sirasi."""
    if not len(points) or not len(path):
        return []
    d2 = ((np.asarray(points)[:, None] - np.asarray(path)[None]) ** 2).sum(-1).min(1)
    return [int(i) for i in np.flatnonzero(d2 <= radius ** 2)]


def pick_rsu(junctions, path, k=RSU_MAX, radius=RSU_NEAR_M):
    """junctions: [(id, x, y, z, ex, ey)]. Guzergahlarin en cok gectigi k kavsak; direk kavsak kutusunun kosesinde (VARSAYIM)."""
    path = np.asarray(path).reshape(-1, 2)
    score = [(-int((((path - (j[1], j[2])) ** 2).sum(-1) <= radius ** 2).sum()), j) for j in junctions]
    return [{"id": -(j[0] + 1), "x": r3(j[1] + j[4]), "y": r3(j[2] + j[5]), "z": r3(j[3]), "yaw": 0.0}
            for s, j in sorted(score)[:k] if s < 0]


def lidar_hits(raw, half_deg):
    """Semantik lidar ham verisi -> ({aktor: nokta}, yatay kapsama orani). Kapsama < 1: tarama yarim, referans kullanilmaz."""
    d = np.frombuffer(raw, np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4"), ("cos", "f4"), ("idx", "u4"), ("tag", "u4")]))
    ids, n = np.unique(d["idx"][d["idx"] > 0], return_counts=True)
    az = np.degrees(np.arctan2(d["y"], d["x"]))
    bins = max(1, int(2 * half_deg // 10))
    h = np.histogram(az, bins=bins, range=(-half_deg, half_deg))[0]
    return {int(i): int(c) for i, c in zip(ids, n)}, round(float((h > 0).mean()), 3)


def ref_attrs(s):
    """Referans lidar ayarlari. CARLA taramayi `sensor_tick` araliginda bile TEK TIKIN suresiyle (DT) ilerletir: donus 1/DT Hz olmazsa
    her olcum yalniz DT x donus kadarlik dilimdir (ilk on deneyde 1 Hz -> %10). Isin sayisi da DT basina hesaplanir."""
    return {"range": min(s.range_m, 150.0), "channels": REF_CH, "upper_fov": REF_EL[1], "lower_fov": REF_EL[0],
            "horizontal_fov": 2 * s.half, "rotation_frequency": 1.0 / DT, "sensor_tick": REF_PERIOD,
            "points_per_second": int(round(REF_CH * 2 * s.half / REF_DEG / DT))}


def check_coverage(ref):
    """Referans lidar satirlarinin ortanca yatay kapsamasi; tarama yarimsa sahne yazilmadan durulur."""
    cov = [r["cov"] for r in ref if r["sensor"] != "cam_front_pix"]
    med = float(np.median(cov)) if cov else 0.0
    if med < REF_MIN_COV:
        raise RuntimeError(f"referans taramasi yarim: ortanca kapsama {med:.3f} < {REF_MIN_COV} ({len(cov)} satir)")
    return med


# ── CARLA ───────────────────────────────────────────────────────────────────

def write_static(world, carla, root, town):
    """Sabit kutular, aktor koyulmadan once, kasaba basina bir kez."""
    import json
    import lzma
    p = Path(root) / "static" / f"{town}.json.xz"
    if p.exists():
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    lab, box = [], []
    for name, label in carla.CityObjectLabel.names.items():
        if name in ("NONE", "Any", "Roads", "RoadLines", "Sidewalks", "Ground", "Terrain", "Sky", "Water", "Pedestrians"):
            continue
        for b in world.get_level_bbs(label):
            lab.append(name)
            box.append([r3(x) for x in (b.location.x, b.location.y, b.location.z, b.extent.x, b.extent.y, b.extent.z,
                                        b.rotation.roll, b.rotation.pitch, b.rotation.yaw)])
    atomic_write(p, lambda f: f.write(lzma.compress(json.dumps({"label": lab, "box": box}).encode())))


def guess_paths(cmap, actors, rng):
    """Araclarin olasi guzergahi (trafik yoneticisi baska dallar secebilir; yalniz yaya ve RSU yerlestirmek icin)."""
    pts = []
    for a in actors:
        w = cmap.get_waypoint(a.get_location())
        for _ in range(PATH_STEPS):
            if w is None:
                break
            pts.append((w.transform.location.x, w.transform.location.y))
            nx = w.next(PATH_STEP_M)
            w = rng.choice(nx) if nx else None
    return np.array(pts).reshape(-1, 2)


def spawn(world, carla, tm, tm_port, rng, log):
    lib, cmap = world.get_blueprint_library(), world.get_map()
    sp = cmap.get_spawn_points()
    rng.shuffle(sp)
    cars_bp = sorted((b for b in lib.filter("vehicle.*") if int(b.get_attribute("number_of_wheels")) == 4), key=lambda b: b.id)
    moto_bp = sorted((b for b in lib.filter("vehicle.*") if int(b.get_attribute("number_of_wheels")) == 2 and b.id not in BICYCLES),
                     key=lambda b: b.id)
    bike_bp = [lib.find(i) for i in BICYCLES]
    out, used = {"vehicle": [], "motorcycle": [], "bicycle": [], "pedestrian": []}, set()

    def put(kind, bps, n, order):
        for i in order:
            if len(out[kind]) >= n:
                break
            if i in used:
                continue
            a = world.try_spawn_actor(rng.choice(bps), sp[i])
            if a is not None:
                used.add(i)
                a.set_autopilot(True, tm_port)
                tm.update_vehicle_lights(a, True)                    # yoksa isik durumu hep 0 (CAM/BSM alani bos kalir)
                out[kind].append(a)
    put("vehicle", cars_bp, N_CARS, range(len(sp)))
    world.tick()
    path = guess_paths(cmap, out["vehicle"], rng)
    near = near_path([(s.location.x, s.location.y) for s in sp], path, PED_NEAR_M)
    rng.shuffle(near)
    near += [i for i in range(len(sp)) if i not in set(near)]        # yakinda yer kalmadiysa herhangi biri
    put("motorcycle", moto_bp, N_MOTO, near)
    put("bicycle", bike_bp, N_BIKE, near)
    for b in out["bicycle"]:
        tm.set_desired_speed(b, rng.uniform(*BIKE_KMH))
    walkers = sorted(lib.filter("walker.pedestrian.*"), key=lambda b: b.id)
    nav, tries = [], 0
    while len(nav) < 6 * N_PED and tries < 4000:
        tries += 1
        l = world.get_random_location_from_navigation()
        if l is not None and near_path([(l.x, l.y)], path, PED_NEAR_M):
            nav.append(l)
    ctrl_bp, ctrls = lib.find("controller.ai.walker"), []
    for l in list(nav):
        if len(out["pedestrian"]) >= N_PED:
            break
        bp = rng.choice(walkers)
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "false")
        a = world.try_spawn_actor(bp, carla.Transform(carla.Location(l.x, l.y, l.z + 1.0)))
        if a is not None:
            out["pedestrian"].append(a)
    world.tick()
    for a in out["pedestrian"]:
        c = world.spawn_actor(ctrl_bp, carla.Transform(), attach_to=a)
        ctrls.append(c)
    world.tick()
    for a, c in zip(out["pedestrian"], ctrls):
        c.start()
        c.go_to_location(rng.choice(nav))
        c.set_max_speed(rng.uniform(1.0, 1.8))                       # m/s, VARSAYIM
    log(f"  yerlesti: {({k: len(v) for k, v in out.items()})}, yaya adayi {len(nav)}")
    return out, ctrls, nav, path


def spawn_ref(world, carla, observers, q, camera):
    """Referans: saniyede bir tam tarama yapan yogun semantik lidarlar (S2a A yolu). Kapsama her kayitta olculur."""
    from sensor_geom import SENSORS, mounts
    lib, out = world.get_blueprint_library(), []
    for a in observers:
        bb = a.bounding_box
        o = np.array([bb.location.x, bb.location.y, bb.location.z])
        for s, m in zip(SENSORS, mounts((bb.extent.x, bb.extent.y, bb.extent.z))):
            x, y, z = (float(v) for v in o + m)
            tf = carla.Transform(carla.Location(x, y, z), carla.Rotation(yaw=s.yaw))
            bp = lib.find("sensor.lidar.ray_cast_semantic")
            for k, v in ref_attrs(s).items():
                bp.set_attribute(k, str(v))
            e = world.spawn_actor(bp, tf, attach_to=a)
            e.listen(lambda d, i=a.id, s=s: q.put((d.frame, i, s.id, s.half, bytes(d.raw_data))))
            out.append(e)
            if camera and s.name == "cam_front":
                bp = lib.find("sensor.camera.instance_segmentation")
                for k, v in {"image_size_x": 1600, "image_size_y": 900, "fov": 2 * s.half, "sensor_tick": REF_PERIOD}.items():
                    bp.set_attribute(k, str(v))
                e = world.spawn_actor(bp, tf, attach_to=a)
                e.listen(lambda d, i=a.id: q.put((d.frame, i, "cam_front_pix", None, bytes(d.raw_data))))
                out.append(e)
    return out


def seg_blobs(raw, width=1600):
    """Ornek segmentasyonu (BGRA) -> {nesne: [etiket, piksel, x0, y0, x1, y1]}, yalniz SEG_TAGS. R = anlamsal etiket; G + 256 B =
    Unreal nesne kimliginin dusuk 16 biti, AKTOR KIMLIGI DEGIL (ikinci on denemede hicbiri eslesmedi): aktore kutu izdusumuyle baglanir."""
    im = np.frombuffer(raw, np.uint8).reshape(-1, 4).astype(np.int64)
    k = np.flatnonzero(np.isin(im[:, 2], list(SEG_TAGS)))
    uid, inv = np.unique(im[k, 2] * 65536 + im[k, 1] + 256 * im[k, 0], return_inverse=True)
    out = {}
    for i, u in enumerate(uid):
        y, x = np.divmod(k[inv == i], width)
        out[int(u)] = [int(u >> 16), len(x), int(x.min()), int(y.min()), int(x.max()), int(y.max())]
    return out


def ref_row(item):
    frame, obs, sensor, half, raw = item
    if half is None:
        return {"frame": frame, "obs": obs, "sensor": sensor, "cov": 1.0, "hits": {}, "blobs": seg_blobs(raw)}
    hits, cov = lidar_hits(raw, half)
    return {"frame": frame, "obs": obs, "sensor": sensor, "cov": cov, "hits": hits}


def run_scene(sid, town, seed, a, log):
    import carla
    t0 = time.time()
    client = carla.Client("localhost", a.port)
    client.set_timeout(30.0)
    world = client.get_world()
    name = world.get_map().name.split("/")[-1].replace("_Opt", "")
    if name != town:
        raise RuntimeError(f"sunucu haritasi {name}, istenen {town}")
    st = world.get_settings()
    st.synchronous_mode, st.fixed_delta_seconds = True, DT
    world.apply_settings(st)
    world.set_weather(carla.WeatherParameters.ClearNoon)             # kosullar cevrimdisi; isik geometriyi degistirmez
    write_static(world, carla, a.root, town)
    tm = client.get_trafficmanager(a.tm_port)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(seed)
    tm.set_global_distance_to_leading_vehicle(2.0)
    tm.set_hybrid_physics_mode(False)
    world.set_pedestrians_seed(seed)
    world.set_pedestrians_cross_factor(0.2)                          # VARSAYIM
    rng = random.Random(seed)
    groups, ctrls, nav, path = spawn(world, carla, tm, a.tm_port, rng, log)
    sensors, q = [], queue.Queue()
    actors = [x for g in groups.values() for x in g]
    try:
        js = {}
        for w, _ in world.get_map().get_topology():
            if w.is_junction:
                j = w.get_junction()
                b = j.bounding_box
                js[j.id] = (j.id, b.location.x, b.location.y, w.transform.location.z, b.extent.x, b.extent.y)
        rank = {x.id: i for i, x in enumerate(groups["vehicle"])}
        motor = groups["vehicle"] + groups["motorcycle"]
        meta = [{"id": x.id, "kind": k, "type_id": x.type_id, "rank": rank.get(x.id),
                 "bb": [r3(v) for v in (x.bounding_box.location.x, x.bounding_box.location.y, x.bounding_box.location.z)],
                 "ext": [r3(v) for v in (x.bounding_box.extent.x, x.bounding_box.extent.y, x.bounding_box.extent.z)]}
                for k, g in groups.items() for x in g]
        for _ in range(WARMUP_TICKS):
            world.tick()
        if a.ref:
            sensors = spawn_ref(world, carla, groups["vehicle"][:int(os.environ.get("CPM_REF_N", N_CORE))], q, a.ref_camera)
            for x in groups["pedestrian"]:                           # AI denetleyicisi carpismayi kapatir: lidar yuruyen yayayi gormez
                x.set_collisions(True)
        rays, f0, t_ray = None, None, 0.0
        rsu = pick_rsu(list(js.values()), path)
        if a.rays:
            import ray_visibility as rv
            none = carla.CityObjectLabel.names["NONE"]
            rays = rv.Recorder([rv.Caster(world, carla.Location, carla.Vector3D, none, m) for m in a.rays], meta,
                               range(N_CORE), range(len(groups["vehicle"])), rsu)
        rows, ref, dead, t1 = [], [], set(), time.time()
        for t in range(a.ticks):
            t2 = time.time()
            frame = world.tick()
            t3 = time.time()
            snap = world.get_snapshot()
            if snap.frame != frame:
                raise RuntimeError(f"tik hizasi bozuk: {snap.frame} != {frame}")
            pose = [pose_row(x.id, s) for x in actors if (s := snap.find(x.id)) is not None]
            alive = {p[0] for p in pose}
            dead |= {x.id for x in actors} - alive
            rows.append({"t": t, "frame": frame, "a": pose, "c": [control_row(x) for x in motor if x.id in alive]})
            if t % 100 == 99:                                        # hedefine varan ya da takilan yayaya yeni hedef
                for p, c in zip(groups["pedestrian"], ctrls):
                    if p.id in alive:
                        c.go_to_location(rng.choice(nav))
            while not q.empty():
                ref.append(ref_row(q.get()))
            if rays and f0 is None and ref:
                f0 = ref[0]["frame"]
            if rays and f0 is not None:                              # dunya iki tik arasinda donuk: isinlar referansla ayni kareye
                if (frame - f0) % round(REF_PERIOD / DT) == 0:
                    rays.tick(frame, pose)
                else:
                    rays.plain_ticks.append(t3 - t2)
                t_ray += time.time() - t3
        tick_s = (time.time() - t1 - t_ray) / a.ticks
        while True:                                                  # gec gelen taramalar
            try:
                ref.append(ref_row(q.get(timeout=3.0)))
            except queue.Empty:
                break
        if a.ref:
            log(f"  {sid}: referans ortanca kapsama {check_coverage(ref):.3f}")
        head = {"scenario_id": sid, "town": town, "seed": seed, "dt": DT, "weather": "ClearNoon", "carla": client.get_server_version(),
                "actors": meta, "rsu": rsu, "n_junctions": len(js), "died": sorted(dead),
                "tick_s": round(tick_s, 4), "wall_s": round(time.time() - t0, 1)}
        if a.ref:                                                    # once ref: sahne dosyasi "bitti" isaretidir
            write_jsonl_xz(Path(a.root) / "ref" / f"{sid}.ref.jsonl.xz", sorted(ref, key=lambda r: (r["frame"], r["obs"], str(r["sensor"]))))
        if rays:
            (Path(a.root) / "ray").mkdir(exist_ok=True)
            d = rays.arrays(time.time() - t0 - t_ray - tick_s * a.ticks)
            atomic_write(Path(a.root) / "ray" / f"{sid}.npz", lambda f: np.savez_compressed(f, **d))
        write_jsonl_xz(scene_path(a.root, sid), [head] + rows)
        log(f"  {sid}: {len(rows)} tik, tik {1000 * tick_s:.0f} ms, toplam {head['wall_s']} s, RSU {len(head['rsu'])}, olen {len(dead)}, ref {len(ref)}")
    finally:
        for x in sensors:
            x.stop()
        for c in ctrls:
            c.stop()
        client.apply_batch([carla.command.DestroyActor(x) for x in sensors + ctrls + actors])
        world.tick()


def _child(sid, town, seed, a):
    def log(m):
        line = f"[{time.strftime('%F %T')}] {m}"
        print(line, flush=True)
        with open(Path(a.root) / "logs" / f"gen_{town}_{a.port}.log", "a") as f:
            f.write(line + "\n")
    run_scene(sid, town, seed, a, log)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--town", required=True, choices=["Town04", "Town05", "Town10HD"])
    p.add_argument("--offset", type=int, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--tm-port", type=int, default=8000)
    p.add_argument("--ticks", type=int, default=int(DURATION_S / DT))
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--ref", action="store_true")
    p.add_argument("--ref-camera", action="store_true")
    p.add_argument("--rays", type=lambda v: v.split(","), default=[])
    a = p.parse_args(argv)
    if a.rays and (not a.ref or set(a.rays) - {"cast", "project"}):
        p.error("--rays cast,project yalniz --ref ile")
    (Path(a.root) / "logs").mkdir(parents=True, exist_ok=True)
    stop = []
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.append(1))                  # suren sahne biter, sonra durulur
    failed = 0
    for i in range(a.offset, a.offset + a.count):
        sid = f"s{i:05d}"
        if stop:
            break
        if scene_path(a.root, sid).exists():
            continue
        c = mp.get_context("spawn").Process(target=_child, args=(sid, a.town, a.seed + i, a), daemon=True)
        c.start()
        c.join(a.timeout)
        if c.exitcode is None:
            c.kill()
            c.join()
        if not scene_path(a.root, sid).exists():
            failed += 1
            print(f"HATA {sid}: cikis {c.exitcode}", flush=True)
    sys.exit(75 if stop else int(failed > 0))


if __name__ == "__main__":
    main()
