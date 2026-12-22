"""
CARLA CP+MBD veri seti uretim scripti.
CARLA 0.9.15 + OpenCDA + CPM JSON encoder (ETSI TS 103 324-style alanlar) + Attack injector

Kullanim:
  python cp_scenario_gen.py --scenarios 500 --attack-ratio 0.2 --output carla_cp_dataset
"""

import argparse
import json
import os
import sys
import time
import math
import random
import signal
import csv
import multiprocessing as mp
from pathlib import Path
from typing import List, Dict

import carla

sys.path.insert(0, str(Path(__file__).parent))
from cpm_encoder import encode_cpm, cpm_to_dict, SENSOR_CONFIG
from attack_injector import AttackerFleet, ATTACK_TYPES

# --- Konfigurasyonlar ---

# Y1 : Town03 CARLA 0.9.15 imajinda cokuyor -> Town04. Sunucu *_Opt harita ile acilir
# (scripts/carla_docker/carla_up.sh); buradaki ad yalniz etikettir.
TOWNS = ["Town04", "Town05", "Town10HD"]
CP_VEHICLE_COUNT = 8        # CPM uretecek arac sayisi
BG_VEHICLE_COUNT = 30       # Arka plan trafik araci
SCENARIO_DURATION_S = 90    # Senaryo suresi (saniye)
TICK_INTERVAL_S = 0.1       # 10 Hz CPM uretimi
CARLA_HOST = "localhost"
CARLA_PORT = 2000
TM_PORT = 8000
CARLA_TIMEOUT = 10.0
WARMUP_TICKS = 50           # Ilk 5 saniye warmup (saldiri yok)

ATTACKER_RATIOS = [0.1, 0.2, 0.3, 0.5]

# Hava durumu: senaryo basinda rastgele secilir. Paper'da "clear/cloudy/light rain"
# iddiasi bunu karsiliyor. CARLA WeatherParameters preset'leri kullaniliyor.
WEATHER_PRESETS = [
    "ClearNoon", "CloudyNoon", "WetNoon",
    "ClearSunset", "CloudySunset",
]


def parse_args():
    p = argparse.ArgumentParser(description="CP+MBD CARLA Dataset Generator")
    p.add_argument("--scenarios", type=int, default=500)
    p.add_argument("--output", type=str, default="carla_cp_dataset")
    p.add_argument("--attack-ratio", type=float, default=None,
                   help="Sabit saldirici orani (None=degisken)")
    p.add_argument("--attack-type", type=str, default=None,
                   help=f"Sabit saldiri tipi (None=degisken). Secenekler: {ATTACK_TYPES}")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true",
                   help="Tamamlanmis senaryolari atla (checkpoint'ten devam)")
    p.add_argument("--clean", action="store_true",
                   help="E0c: saldirisiz temiz CPM (clean/) + dunya gercegi (truth/); saldiri inject_offline.py ile")
    p.add_argument("--port", type=int, default=2000, help="CARLA RPC portu")
    p.add_argument("--tm-port", type=int, default=8000, help="Traffic Manager portu (paralel sunucularda farkli)")
    p.add_argument("--scenario-offset", type=int, default=0,
                   help="Senaryo numaralandirma baslangic offseti (multi-batch icin)")
    p.add_argument("--town", type=str, default=None,
                   help="Sabit town (None=random). CARLA bu map ile baslatilmis olmali.")
    return p.parse_args()


def setup_carla_world(client: carla.Client, town: str, weather_preset: str = "ClearNoon"):
    # load_world() headless modda UE4 signal 11 crash'ine yol aciyor.
    # CARLA, run_overnight.sh tarafindan -map <town> flag'i ile baslatiliyor;
    # burada mevcut world'u kullaniyoruz, map reload yapmiyoruz.
    world = client.get_world()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = TICK_INTERVAL_S
    world.apply_settings(settings)
    # Hava durumu (M1): senaryo basina random preset uygula.
    weather = getattr(carla.WeatherParameters, weather_preset,
                      carla.WeatherParameters.ClearNoon)
    world.set_weather(weather)
    tm = client.get_trafficmanager(TM_PORT)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(42)
    tm.set_global_distance_to_leading_vehicle(2.0)
    # Hybrid physics: CARLA hybrid mode set_hero() olmadan tum araclari kinematic
    # birakir (smoke testte tum araclar speed=0). Eski 494 dataset hybrid OFF
    # uretildi; full physics tum araclar icin koru. Paper M2 cumlesi PHASE C
    # sonrasi kaldirilacak.
    tm.set_hybrid_physics_mode(False)
    return world, tm


def spawn_vehicles(world: carla.World, tm: carla.TrafficManager,
                   cp_count: int, bg_count: int, seed: int):
    blueprint_library = world.get_blueprint_library()
    spawn_points = world.get_map().get_spawn_points()
    rng = random.Random(seed)
    rng.shuffle(spawn_points)

    car_bps = [bp for bp in blueprint_library.filter("vehicle.*")
               if int(bp.get_attribute("number_of_wheels")) == 4]
    rng.shuffle(car_bps)

    cp_vehicles = []
    bg_vehicles = []

    # CP araclari
    for i in range(min(cp_count, len(spawn_points))):
        bp = rng.choice(car_bps)
        bp.set_attribute("role_name", f"cp_{i}")
        transform = spawn_points[i]
        actor = world.try_spawn_actor(bp, transform)
        if actor:
            actor.set_autopilot(True, TM_PORT)
            cp_vehicles.append(actor)

    # Arka plan araclari
    for i in range(cp_count, min(cp_count + bg_count, len(spawn_points))):
        bp = rng.choice(car_bps)
        transform = spawn_points[i]
        actor = world.try_spawn_actor(bp, transform)
        if actor:
            actor.set_autopilot(True, TM_PORT)
            bg_vehicles.append(actor)

    # Spawn sonrasi: hemen destroy edilen arac varsa cikar
    world.tick()
    cp_vehicles = [v for v in cp_vehicles if v.is_alive]
    bg_vehicles = [v for v in bg_vehicles if v.is_alive]

    return cp_vehicles, bg_vehicles


def cleanup_actors(world: carla.World, actors: List):
    for a in actors:
        try:
            if a.is_alive:
                a.destroy()
        except Exception:
            pass


def spawn_sensors_for_cp(world: carla.World, cp_vehicles: List):
    """Her CP araca semantic LiDAR + GNSS sensoru baglar; listen callback
    ile per-tick sensor_cache guncellenir. Paper §3 'physics-based ray
    intersection' ve 'GNSS sensor output' iddialarini karsilar.
    Returns: (sensor_actors_list, sensor_cache_dict)
    sensor_cache[vehicle_id] = {'visible_actor_ids': set, 'gnss': (lat,lon,alt)}"""
    sensor_actors = []
    sensor_cache: Dict[int, dict] = {}
    bp_lib = world.get_blueprint_library()

    lidar_bp = bp_lib.find("sensor.lidar.ray_cast_semantic")
    lidar_bp.set_attribute("range", "80.0")          # paper Table 2 radar/max
    lidar_bp.set_attribute("rotation_frequency", "10")
    lidar_bp.set_attribute("channels", "32")
    lidar_bp.set_attribute("points_per_second", "100000")
    lidar_bp.set_attribute("upper_fov", "10.0")
    lidar_bp.set_attribute("lower_fov", "-30.0")

    gnss_bp = bp_lib.find("sensor.other.gnss")
    # 0.5 m ~ 0.0000045 derece (1 deg lat ~ 111 km)
    gnss_bp.set_attribute("noise_lat_stddev", "0.0000045")
    gnss_bp.set_attribute("noise_lon_stddev", "0.0000045")
    gnss_bp.set_attribute("noise_alt_stddev", "0.0")
    gnss_bp.set_attribute("noise_lat_bias", "0.0")
    gnss_bp.set_attribute("noise_lon_bias", "0.0")
    gnss_bp.set_attribute("sensor_tick", "0.1")

    sensor_tf = carla.Transform(carla.Location(x=0.0, y=0.0, z=1.8))

    for cp in cp_vehicles:
        sensor_cache[cp.id] = {
            "visible_actor_ids": set(),
            "gnss": None,
            "prev_velocity": None,  # (vx, vy) — finite-diff acceleration icin
        }

        # Closure with explicit binding
        def _lidar_cb(vid):
            def cb(data):
                ids = set()
                for det in data:
                    # object_idx > 0 ve vehicle/pedestrian/bicycle tag
                    if det.object_idx > 0 and det.object_tag in (12, 13, 14, 15, 16, 18, 19):
                        ids.add(int(det.object_idx))
                sensor_cache[vid]["visible_actor_ids"] = ids
            return cb

        def _gnss_cb(vid):
            def cb(data):
                sensor_cache[vid]["gnss"] = (data.latitude, data.longitude, data.altitude)
            return cb

        lidar = world.try_spawn_actor(lidar_bp, sensor_tf, attach_to=cp)
        if lidar is not None:
            lidar.listen(_lidar_cb(cp.id))
            sensor_actors.append(lidar)

        gnss = world.try_spawn_actor(gnss_bp, sensor_tf, attach_to=cp)
        if gnss is not None:
            gnss.listen(_gnss_cb(cp.id))
            sensor_actors.append(gnss)

    return sensor_actors, sensor_cache


def get_nearby_actors(ego, all_actors, max_range: float = 80.0):
    # is_alive: CARLA TM actor'u mid-scenario destroy edebilir → C++ terminate
    if not ego.is_alive:
        return []
    try:
        ego_loc = ego.get_location()
    except Exception:
        return []
    nearby = []
    for a in all_actors:
        if a.id == ego.id:
            continue
        if not a.is_alive:
            continue
        try:
            loc = a.get_location()
        except Exception:
            continue
        dist = math.sqrt((loc.x - ego_loc.x)**2 + (loc.y - ego_loc.y)**2)
        if dist <= max_range:
            nearby.append(a)
    return nearby


def run_scenario(client: carla.Client, scenario_id: str,
                 town: str, attack_type: str, attacker_ratio: float,
                 seed: int, output_dir: Path,
                 weather_preset: str = "ClearNoon", clean: bool = False) -> Dict:
    """Tek bir senaryo calistirir ve CPM dataseti dosyasina yazar."""
    random.seed(seed)   # cpm_encoder gurultusu (global random) senaryo tohumuna bagli
    world, tm = setup_carla_world(client, town, weather_preset=weather_preset)
    cp_vehicles, bg_vehicles = spawn_vehicles(
        world, tm, CP_VEHICLE_COUNT, BG_VEHICLE_COUNT, seed
    )
    all_vehicles = cp_vehicles + bg_vehicles

    # F1-impl: LiDAR + GNSS sensorleri her CP araca bagla.
    sensor_actors, sensor_cache = spawn_sensors_for_cp(world, cp_vehicles)
    # Birkac warmup tick'i ile sensor cache dolar
    for _ in range(3):
        try:
            world.tick()
        except Exception:
            break

    if clean:
        attacker_ratio = 0.0   # temiz uretim: saldirgan yok (n_attackers_for(0) == 0)
    fleet = AttackerFleet(
        attacker_ratio=attacker_ratio,
        attack_type=attack_type,
        cp_vehicle_ids=[v.id for v in cp_vehicles],
        seed=seed,
    )

    cpm_records = []
    truth_records = []
    cp_ids = {v.id for v in cp_vehicles}
    total_ticks = int(SCENARIO_DURATION_S / TICK_INTERVAL_S)

    for tick in range(total_ticks):
        try:
            world.tick()
        except Exception:
            break  # CARLA server kapandiysa dur
        sim_time = tick * TICK_INTERVAL_S

        tick_cpms = []
        # Her CP araci icin CPM uret
        for ego in cp_vehicles:
            if not ego.is_alive:
                continue
            try:
                nearby = get_nearby_actors(ego, all_vehicles)
            except Exception:
                continue
            is_warmup = tick < WARMUP_TICKS

            # F1-impl: LiDAR-visible filtresi + GNSS reading.
            cache = sensor_cache.get(ego.id, {})
            visible_ids = cache.get("visible_actor_ids", None)
            gnss_reading = cache.get("gnss", None)

            # F3-fix-v2: finite-diff acceleration. CARLA TM autopilot araclarda
            # get_acceleration() 0 doner; dv/dt ile gercek ivme hesaplanir.
            try:
                vel = ego.get_velocity()
                cur_v = (vel.x, vel.y)
            except Exception:
                cur_v = None
            prev_v = cache.get("prev_velocity")
            if cur_v is not None and prev_v is not None:
                dvx = cur_v[0] - prev_v[0]
                dvy = cur_v[1] - prev_v[1]
                # Isaretli boyuna ivme (hakem 2 #15): dv'nin arac yonune izdusumu
                yaw_r = math.radians(ego.get_transform().rotation.yaw)
                acc_value = (dvx * math.cos(yaw_r) + dvy * math.sin(yaw_r)) / TICK_INTERVAL_S
                # Clip spawn/teleport spikes (realistic acc <= 20 m/s^2)
                if abs(acc_value) > 20.0:
                    acc_value = 0.0
            else:
                acc_value = 0.0
            if cur_v is not None:
                cache["prev_velocity"] = cur_v

            try:
                if fleet.is_attacker(ego.id) and not is_warmup:
                    base_cpm = encode_cpm(
                        ego, nearby, sim_time,
                        scenario_id=scenario_id, timestep=tick,
                        attack_label=attack_type,
                        gnss_reading=gnss_reading,
                        visible_actor_ids=visible_ids,
                        acceleration=acc_value,
                    )
                    injected = fleet.inject(ego.id, base_cpm, tick_cpms)
                    tick_cpms.extend(injected)
                else:
                    cpm = encode_cpm(
                        ego, nearby, sim_time,
                        scenario_id=scenario_id, timestep=tick,
                        attack_label="benign",
                        gnss_reading=gnss_reading,
                        visible_actor_ids=visible_ids,
                        acceleration=acc_value,
                    )
                    tick_cpms.append(cpm)
            except Exception:
                continue

        cpm_records.extend([cpm_to_dict(c) for c in tick_cpms])
        if clean:
            # Dunya gercegi (yalniz OLCUM: eslestirme precision/recall, hayalet kabul, kacan nesne)
            actors = []
            for v in all_vehicles:
                try:
                    if not v.is_alive:
                        continue
                    tf, vel = v.get_transform(), v.get_velocity()
                except Exception:
                    continue
                actors.append({"id": v.id, "cp": v.id in cp_ids,
                               "x": round(tf.location.x, 3), "y": round(tf.location.y, 3),
                               "yaw": round(tf.rotation.yaw, 2),
                               "vx": round(vel.x, 3), "vy": round(vel.y, 3)})
            truth_records.append({"timestep": tick, "sim_time": round(sim_time, 3), "actors": actors})

    # Dataset dosyasina yaz
    out_file = output_dir / ("clean" if clean else "dataset") / f"{scenario_id}.jsonl"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_suffix(".jsonl.tmp")
    with open(tmp, "w") as f:
        for rec in cpm_records:
            f.write(json.dumps(rec) + "\n")
    tmp.replace(out_file)
    if clean:
        tf_ = output_dir / "truth" / f"{scenario_id}.truth.jsonl"
        tf_.parent.mkdir(parents=True, exist_ok=True)
        with open(tf_, "w") as f:
            for rec in truth_records:
                f.write(json.dumps(rec) + "\n")

    stats = {
        "scenario_id": scenario_id,
        "town": town,
        "attack_type": attack_type,
        "attacker_ratio": attacker_ratio,
        "weather": weather_preset,
        "cp_vehicles": len(cp_vehicles),
        "total_cpms": len(cpm_records),
        "attackers": sum(1 for v in cp_vehicles if fleet.is_attacker(v.id)),
        "seed": seed,
    }

    cleanup_actors(world, sensor_actors)
    cleanup_actors(world, all_vehicles)
    return stats


def _scenario_worker(global_i: int, town: str, attack_type: str, attacker_ratio: float,
                     seed: int, output_dir_str: str, checkpoint_str: str,
                     stats_str: str, log_str: str, weather_preset: str = "ClearNoon",
                     clean: bool = False):
    """Her senaryo icin ayri subprocess. SIGABRT sadece bu process'i olduruyor;
    ana process devam ediyor. Bu sayede actor destroy race condition izole oluyor."""
    output_dir = Path(output_dir_str)
    scenario_id = f"s{global_i:05d}"

    def _log(msg):
        ts = time.strftime("%Y-%m-%dT%H:%M:%S")
        line = f"[{ts}] {msg}"
        sys.stdout.write(line + "\n")
        sys.stdout.flush()
        with open(log_str, "a") as f:
            f.write(line + "\n")

    # Her worker kendi CARLA baglantisini olusturuyor
    client = carla.Client(CARLA_HOST, CARLA_PORT)
    client.set_timeout(CARLA_TIMEOUT)

    stats = run_scenario(client, scenario_id, town, attack_type, attacker_ratio,
                         seed, output_dir, weather_preset=weather_preset, clean=clean)

    with open(stats_str, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=list(stats.keys())).writerow(stats)
    with open(checkpoint_str, "a") as f:
        f.write(scenario_id + "\n")
    _log(f"  -> {stats['total_cpms']} CPM kaydi yazildi")


def main():
    args = parse_args()
    global CARLA_PORT, TM_PORT
    CARLA_PORT, TM_PORT = args.port, args.tm_port
    rng = random.Random(args.seed)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    log_file = output_dir / "logs" / "generation.log"
    log_file.parent.mkdir(exist_ok=True)
    stats_file = output_dir / "logs" / "scenario_stats.csv"

    checkpoint_file = output_dir / "checkpoints" / "completed.txt"
    checkpoint_file.parent.mkdir(exist_ok=True)
    completed = set()
    if args.resume and checkpoint_file.exists():
        completed = set(checkpoint_file.read_text().splitlines())

    def log(msg):
        ts = time.strftime("%Y-%m-%dT%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line)
        with open(log_file, "a") as f:
            f.write(line + "\n")

    # CSV header
    if not stats_file.exists():
        with open(stats_file, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "scenario_id", "town", "attack_type", "attacker_ratio", "weather",
                "cp_vehicles", "total_cpms", "attackers", "seed"
            ])
            writer.writeheader()

    # CARLA'nin hazir oldugunu dogrula (sadece test, client burada tutulmuyor)
    _c = carla.Client(CARLA_HOST, CARLA_PORT)
    _c.set_timeout(CARLA_TIMEOUT)
    log(f"CARLA baglantisi: {_c.get_server_version()}")
    del _c  # Fork oncesi baglanti kapaniyor

    running = [True]
    def handle_sig(sig, frame):
        log("SIGTERM/SIGINT alindi, mevcut senaryo bittikten sonra durulacak...")
        running[0] = False
    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)

    log(f"Toplam {args.scenarios} senaryo uretilecek")
    log(f"Cikti dizini: {output_dir}")

    for i in range(args.scenarios):
        if not running[0]:
            break

        global_i = i + args.scenario_offset
        scenario_id = f"s{global_i:05d}"
        if scenario_id in completed:
            log(f"Atlaniyor (tamamlanmis): {scenario_id}")
            continue

        # Senaryo basina rng: paralel sunucularda (farkli --scenario-offset) hava/tip dizisi tekrarlanmaz
        rng = random.Random(args.seed * 1000003 + global_i)
        town = args.town or rng.choice(TOWNS)
        attack_type = args.attack_type or rng.choice(ATTACK_TYPES)
        attacker_ratio = (args.attack_ratio if args.attack_ratio is not None
                          else rng.choice(ATTACKER_RATIOS))
        weather_preset = rng.choice(WEATHER_PRESETS)
        if args.clean:
            attack_type, attacker_ratio = "none", 0.0
        seed = args.seed + global_i

        log(f"[{i+1}/{args.scenarios}] {scenario_id} | {town} | {attack_type} | ratio={attacker_ratio} | {weather_preset}")

        # Her senaryo izole subprocess'te — SIGABRT sadece onu olduruyor
        p = mp.Process(
            target=_scenario_worker,
            args=(global_i, town, attack_type, attacker_ratio, seed,
                  str(output_dir), str(checkpoint_file),
                  str(stats_file), str(log_file), weather_preset, args.clean),
            daemon=True,
        )
        p.start()
        p.join(timeout=300)  # 5 dk timeout

        if p.exitcode is None:
            p.kill()
            log(f"  HATA: {scenario_id} timeout (300s), devam...")
        elif p.exitcode != 0:
            log(f"  HATA: {scenario_id} basarisiz (exit: {p.exitcode}), devam...")

        # Worker checkpoint'i guncelledi, reload et
        if checkpoint_file.exists():
            completed = set(checkpoint_file.read_text().splitlines())

    log(f"Tamamlandi. {len(completed)} senaryo uretildi.")


if __name__ == "__main__":
    mp.set_start_method("fork")
    main()
