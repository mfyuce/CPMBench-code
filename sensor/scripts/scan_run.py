"""S5 CARLA adimi: kasaba ve arac modeli taramasi (scan_world.carla_scan_* icin komut satiri). Sahip onayi: 20 Ara 2026 (kisa tarama + 6 sahne).
  python scripts/scan_run.py town   --port 2900 --town Town04 --out R/scan
  python scripts/scan_run.py models --port 2900 --out R/scan [--types vehicle.a,vehicle.b]   # bos: butun vehicle.* planlari
Kesilirse ayni komut: var olan cikti atlanir."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan_world as sw                                                            # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("town")
    t.add_argument("--town", required=True)
    t.add_argument("--spacing", type=float, default=10.0)
    t.add_argument("--vox", type=float, default=sw.VOX, help="voksel kenari (m); S5 bolum 8: ince nesne bosluklari icin 0.1 denemesi")
    m = sub.add_parser("models")
    m.add_argument("--types", default="")
    for q in (t, m):
        q.add_argument("--port", type=int, default=2000)
        q.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    import carla
    client = carla.Client("localhost", a.port)
    client.set_timeout(120.0)
    t0 = time.time()
    if a.cmd == "town":
        if (a.out / f"{a.town}.npz").exists():
            print(f"{a.town}: var, atlandi"); return
        sw.carla_scan_town(client, carla, a.town, a.out, spacing=a.spacing, vox=a.vox)
    else:
        if (a.out / "models.npz").exists():
            print("models: var, atlandi"); return
        world = client.get_world()
        s = world.get_settings()
        s.synchronous_mode, s.fixed_delta_seconds = True, 0.1
        world.apply_settings(s)
        types = [x for x in a.types.split(",") if x] or sorted(b.id for b in world.get_blueprint_library().filter("vehicle.*"))
        sw.carla_scan_models(client, carla, types, a.out)
    print(f"{a.cmd}: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
