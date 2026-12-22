"""
Sahne kaydi (sensor deneyi): CARLA'nin yazdigi tek sey budur; mesaj, sensor, kosul ve saldiri cevrimdisi uretilir.

<kok>/scene/<sid>.scene.jsonl.xz   ilk satir baslik, sonra tik basina bir satir
  baslik {"scenario_id","town","seed","dt","weather","actors":[{"id","kind","type_id","bb":[x,y,z],"ext":[ex,ey,ez],"rank"}],
          "rsu":[{"id","x","y","z","yaw"}], "carla", ...}      rank: CPM gonderebilecek 38 aracin sirasi (0-7 cekirdek), digerinde null
  tik    {"t","frame","a":[[id,x,y,z,roll,pitch,yaw,vx,vy,vz,wx,wy,wz]...],"c":[[id,gaz,fren,el_freni,direksiyon,vites,geri,isik]...]}
<kok>/static/<kasaba>.json.xz      sabit kutular: {"label":[...], "box":[[x,y,z,ex,ey,ez,roll,pitch,yaw]...]}
<kok>/ref/<sid>.ref.jsonl.xz       (yalniz on deney) referans lidar: {"frame","obs","sensor","cov","hits":{id: nokta}}

  python scripts/sensor_scene.py index --root R --out scenes.csv        # sensor_plan attacks girdisi
"""
import argparse
import csv
import json
import lzma
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ckpt import atomic_write                                                     # noqa: E402

N_POSE = 13
# sabit engeller; agac kutusu tac genisligini kapsar, bu yuzden varsayilanda YOK (on deneyde iki turlu olculur)
OCCLUDERS = ("Buildings", "Walls", "Bridge", "Static", "Car", "Truck", "Bus")


def write_jsonl_xz(path, rows, preset=6):
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    def w(f):
        with lzma.open(f, "wb", preset=preset) as x:
            for r in rows:
                x.write((json.dumps(r, separators=(",", ":")) + "\n").encode())
    atomic_write(path, w)


def iter_jsonl_xz(path):
    with lzma.open(path, "rt") as f:
        for line in f:
            yield json.loads(line)


def scene_path(root, sid):
    return Path(root) / "scene" / f"{sid}.scene.jsonl.xz"


def read_header(path):
    return next(iter_jsonl_xz(path))


class Scene:
    """Bellekte sahne: pose (T, N, 13) (kayitsiz tikte NaN), actors, ids, ticks, frames."""

    def __init__(self, path):
        it = iter_jsonl_xz(path)
        self.head = next(it)
        self.actors = self.head["actors"]
        self.ids = [a["id"] for a in self.actors]
        col = {i: k for k, i in enumerate(self.ids)}
        self.ticks, self.frames, pose, self.control = [], [], [], []
        for r in it:
            p = np.full((len(self.ids), N_POSE - 1), np.nan)
            for a in r["a"]:
                p[col[a[0]]] = a[1:]
            self.ticks.append(r["t"])
            self.frames.append(r["frame"])
            self.control.append({c[0]: c[1:] for c in r["c"]})
            pose.append(p)
        self.pose = np.array(pose)                                # x,y,z,roll,pitch,yaw,vx,vy,vz,wx,wy,wz
        self.raw_speed = np.hypot(self.pose[:, :, 6], self.pose[:, :, 7])      # CARLA'nin bildirdigi (yalniz denetim icin)
        # CARLA yapay zekali yayayi konum vererek yurutur, hizini 0 bildirir (on denemede ilerleyen yayalarin %99.8-100'u):
        # yaya hizi konum farkindan. Ilk kayitli tikte bir sonraki fark kullanilir.
        ped = [k for k, a in enumerate(self.actors) if a["kind"] == "pedestrian"]
        if ped and len(self.ticks) > 1:
            xy = self.pose[:, ped, :2]
            d = np.full_like(xy, np.nan)
            d[1:] = np.diff(xy, axis=0) / (np.diff(np.array(self.ticks, float)) * self.head.get("dt", 0.1))[:, None, None]
            d[:-1] = np.where(np.isnan(d[:-1]), d[1:], d[:-1])
            self.pose[:, ped, 6:8] = np.where(np.isnan(xy), np.nan, np.nan_to_num(d))
        self.bb = np.array([a["bb"] for a in self.actors], float)
        self.ext = np.array([a["ext"] for a in self.actors], float)
        self.rank = [a.get("rank") for a in self.actors]
        self.senders = sorted((k for k, r in enumerate(self.rank) if r is not None), key=lambda k: self.rank[k])

    def boxes(self, k):
        """Tik sirasi k -> (canli aktor siralari, (merkez, yari olcu, R))."""
        from sensor_geom import boxes_from_pose
        p = self.pose[k]
        live = np.flatnonzero(~np.isnan(p[:, 0]))
        return live, boxes_from_pose(p[live, :3], p[live, 3:6], self.bb[live], self.ext[live])


def load_static(root, town, labels=OCCLUDERS):
    from sensor_geom import rotation
    d = json.loads(lzma.open(Path(root) / "static" / f"{town}.json.xz").read())
    keep = [i for i, l in enumerate(d["label"]) if l in labels]
    b = np.array([d["box"][i] for i in keep], float).reshape(-1, 9)
    return b[:, :3], b[:, 3:6], rotation(b[:, 6], b[:, 7], b[:, 8])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True).add_parser("index")
    s.add_argument("--root", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    heads = [read_header(f) for f in sorted((a.root / "scene").glob("*.scene.jsonl.xz"))]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scenario_id", "town"], extrasaction="ignore")
        w.writeheader()
        w.writerows(heads)
    print(f"{len(heads)} sahne -> {a.out}")


if __name__ == "__main__":
    main()
