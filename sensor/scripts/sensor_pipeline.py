"""
Sensor deneyinin tek islem hatti: sahne + gorunurluk -> algi (sensor_model) -> enjeksiyon (inject_offline) -> ETSI kurali (realism_layers.thin)
-> `xz`. Ara akislar bellekte kalir, ham hali diske yazilmaz (S1h bolum 5). CARLA ve GPU gerekmez.

  python scripts/sensor_pipeline.py build --root R --plan plan.csv --out D --workers 4 [--conditions ...] [--arms ...]
  python scripts/sensor_pipeline.py ldm --data D/day/S3/n8/wire --workers 4       # dedektorlerin okudugu alici haritasi -> D/day/S3/n8/ldm
  python scripts/sensor_pipeline.py mix --data D --arm MIX --cell n38 --assignment kosul_s42.csv --out D/mix/s42/MIX/n38/ldm      # karisik egitim

Cikti D/<kosul>/<kol>/<n38|n8>/wire/<sid>.jsonl.xz + .ann.jsonl.xz + manifest.csv; D/done/<sid>.json, D/stats.csv, D/config.json, D/SHA256SUMS (`sha256sum -c`).
- D/v2x/{cam,vam,bsm}/<sid>.jsonl.xz + .ann: sahne basina TEK; butun kosul, kol ve hucrelerin CPM'iyle ayni gonderen durumu (v2x_messages.py, K13).
- `build --rsu`: ikinci deney icin D/<kosul>/RSU/wire (durust, saldirilardan bagimsiz) D/rsu_coverage.csv ve D/rsu_windows/<sid>.csv (kapsama ici/disi); `rsu --data D/day/MIX/n38/wire` ikisini
  D/day/MIX/n38rsu/wire altinda birlestirir. Ana kayitlar bayragi gormez.
- Saldirganlar plandan (sensor_plan.py); n8, n38'in alt kumesidir: ayni algi, ayni enjeksiyon. ETSI kurali gonderen basina isler, hucreye bagli degildir.
- Sonuc, ayni isi adim adim (sensor_model build, inject_offline --roster --core-dir, realism_layers cps --rules ts103324) yapmakla birebir aynidir.
- Biten sahne atlanir; baska parametre ya da planla yazilmis D reddedilir. manifest sayilari telden gecen akisindir, yogun akis stats.csv'de.
- `ldm` her tikte kayit tutar ve wire'dan birebir turetilir; yer kaplamasin diye yalniz egitilecek hucre icin kurulur.
- `mix`: train/val sahnesi atandigi kosuldan, test sahnesi --test-condition'dan; sembolik bag (kopya yok). Dizin tek bir bolme tohumuna aittir:
  `mixed.csv` bolmeyi tasir, e9_tune baska tohumla okumayi reddeder. Butun kosullarda test: `e9_tune.py rerun --test-sets`.
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from annotations import ann_path, iter_public, read_scenario, scenario_files, scenario_id, write_scenario   # noqa: E402
from attack_injector import ATTACK_MODELS                                                                   # noqa: E402
from ckpt import atomic_write                                                                               # noqa: E402
from eval_unit import STRIDE                                                                                # noqa: E402
from inject_offline import MANIFEST_FIELDS, cell_counts, core_cell, inject_records, planned_attackers       # noqa: E402
from realism_layers import RULE_SETS, ldm_view, stream_stats, thin                                          # noqa: E402
from sensor_model import (ARMS, CONDITIONS, MAIN_CONDITIONS, PARAMS, assign_hardware, observers,      # noqa: E402
                          rsu_ids, rsu_observers, rsu_records)            # noqa: E402
from sensor_plan import read_csv                                                                            # noqa: E402
import v2x_messages as v2x                                                                                  # noqa: E402
from sensor_scene import Scene                                                                              # noqa: E402

CELLS = ("n38", "n8")


def clean_streams(sc, vis, condition, arms, seed):
    """Tek kosulun temiz kayitlari: {kol: [kayit]}, sensor_model build ile ayni icerik ve sira. Ayni donanimli gonderenin kayitlari
    kollar arasinda ORTAK nesnelerdir; sonraki adimlar onlari degistirmez."""
    hw = {arm: assign_hardware(arm, len(sc.senders), sc.head["scenario_id"], seed) for arm in arms}
    out = {arm: [] for arm in arms}
    for i, ob in enumerate(observers(sc, vis, seed)):
        det, memo = ob.detections(condition), {}
        for arm in arms:
            h = hw[arm][i]
            if h not in memo:
                memo[h] = list(ob.records(condition, h, det))
            out[arm] += memo[h]
    return out


def rsu_coverage(sc, vis, sid, cast):
    """Gonderen basina RSU kapsamasi -> (senaryo satirlari, cekirdek araclarin pencere satirlari). in_range: bir RSU'nun menzilinde;
    visible: ayrica o RSU'ya gorunur (geometri; tespit edilmis olmasi gerekmez, o yuzden kosuldan bagimsiz). Senaryoda sure payi, pencerede tik sayisi.
    Pencere eval_unit ile ayni. Konum gercektir; takma adli birim `trueStationID` ile baglanir. KAPSAMA ICI = pencerede visible >= 1."""
    R, rows, win = PARAMS["range"]["lidar"], [], []
    rsu, at = np.array([[p["x"], p["y"]] for p in sc.head.get("rsu", [])], float).reshape(-1, 2), {t: i for i, t in enumerate(sc.ticks)}
    near = (np.linalg.norm(sc.pose[:, :, None, :2] - rsu, axis=3) <= R) if len(rsu) else np.zeros((*sc.pose.shape[:2], 1), bool)
    seen, m = np.zeros_like(near), np.asarray(vis["obs"]) < 0
    seen[[at[int(t)] for t in vis["t"][m]], vis["tgt"][m].astype(int), -vis["obs"][m].astype(int) - 1] = True
    near, seen = near.any(2), (near & seen).any(2)
    w = (np.array(sc.ticks) + STRIDE - 1) // STRIDE
    for k in sc.senders:
        live, core = ~np.isnan(sc.pose[:, k, 0]), sc.ids[k] in cast["core"]
        rows.append({"scenario_id": sid, "town": sc.head.get("town"), "station_id": sc.ids[k], "core": int(core), "n_rsu": len(rsu),
                     "ticks": int(live.sum()), "in_range": round(float(near[live, k].mean()), 4) if live.any() else 0.0,
                     "visible": round(float(seen[live, k].mean()), 4) if live.any() else 0.0})
        if core:
            n, a, b = (np.bincount(w, live & x) for x in (True, near[:, k], seen[:, k]))
            win += [{"scenario_id": sid, "station_id": sc.ids[k], "window": int(q), "ticks": int(n[q]), "in_range": int(a[q]), "visible": int(b[q])}
                    for q in np.flatnonzero(n)]
    return rows, win


def _build_rsu(sc, vis, sid, cfg, out, sha):
    """RSU'lu ikinci deneyin ek akisi, kosul basina bir kez (donanim kola bagli degil). Saldirilardan sonra ve ayri: ana kayitlar degismez."""
    obs, n = list(rsu_observers(sc, vis, cfg["seed"])), {}
    for c in cfg["conditions"]:
        recs = [r for ob in obs for r in rsu_records(ob, c)]
        w, t = thin(recs, [r["stationID"] for r in recs], recs, cfg["rules"])
        w, t = map(list, zip(*sorted(zip(w, t), key=lambda x: (x[0]["timestep"], x[1])))) if w else ([], [])
        p = out / c / "RSU" / "wire" / f"{sid}.jsonl.xz"
        p.parent.mkdir(parents=True, exist_ok=True)
        write_scenario(p, w, t, cfg["preset"])
        for q in (p, ann_path(p)):
            sha[str(q.relative_to(out))] = hashlib.sha256(q.read_bytes()).hexdigest()
        n[c] = len(w)
    return n


def _build(a):
    f, root, out, cfg, plan = a
    t0 = time.time()
    sc = Scene(f)
    sid, seed = sc.head["scenario_id"], cfg["seed"]
    cast = planned_attackers(plan, {"ids": [sc.ids[k] for k in sc.senders], "mix": assign_hardware("MIX", len(sc.senders), sid, seed),
                                    "actors": sc.ids + rsu_ids(sc)})
    with np.load(Path(root) / "vis" / f"{sid}.npz") as z:
        vis = {k: z[k] for k in z.files}
    manifest, stats, sha, n, own = {}, [], {}, 0, None
    for c in cfg["conditions"]:
        clean = clean_streams(sc, vis, c, cfg["arms"], seed)
        for arm in cfg["arms"]:
            recs = clean.pop(arm)
            full, ids, row = inject_records(recs, sid, plan["attack_type"], float(plan["attacker_ratio"]),
                                            cfg["inject_seed"] * 100003 + int(sid.lstrip("s") or 0), model=cfg["attack_model"], cast=cast)
            wire, wid = thin(full, ids, recs, cfg["rules"])
            n += len(recs)
            s = v2x.own_states(full, ids)
            if own is None:
                own = s
            elif s != own:                                                # gonderenin kendi durumu algidan bagimsiz: tek CAM/BSM dosyasi butun hucrelere ait
                raise ValueError(f"{sid}: {c}/{arm} gonderen durumu ilk hucreden farkli; CAM/BSM ortak yazilamaz")
            for cell in CELLS:
                w, t = (wire, wid) if cell == "n38" else core_cell(wire, wid, cast["core"])
                d, dt = (full, ids) if cell == "n38" else core_cell(full, ids, cast["core"])
                p = out / c / arm / cell / "wire" / f"{sid}.jsonl.xz"
                p.parent.mkdir(parents=True, exist_ok=True)
                write_scenario(p, w, t, cfg["preset"])
                for q in (p, ann_path(p)):
                    sha[str(q.relative_to(out))] = hashlib.sha256(q.read_bytes()).hexdigest()
                manifest[f"{c}/{arm}/{cell}"] = dict(row, **cell_counts(w, t))
                stats.append({"scenario_id": sid, "condition": c, "arm": arm, "cell": cell, "xz_bytes": p.stat().st_size + ann_path(p).stat().st_size,
                              **{f"dense_{k}": v for k, v in stream_stats(d, dt).items()}, **{f"wire_{k}": v for k, v in stream_stats(w, t).items()}})
    msgs = v2x.messages(sc, own, seed)
    for q in v2x.write(out / "v2x", sid, msgs, cfg["preset"]):
        sha[str(q.relative_to(out))] = hashlib.sha256(q.read_bytes()).hexdigest()
    rsu = None
    if cfg["rsu"]:
        cov, win = rsu_coverage(sc, vis, sid, cast)
        rsu = {"records": _build_rsu(sc, vis, sid, cfg, out, sha), "coverage": cov}
        q = out / "rsu_windows" / f"{sid}.csv"
        q.parent.mkdir(exist_ok=True)
        _write_csv(q, win, list(win[0]))
        sha[str(q.relative_to(out))] = hashlib.sha256(q.read_bytes()).hexdigest()
    s = round(time.time() - t0, 1)
    done = {"scenario_id": sid, "seconds": s, "manifest": manifest, "stats": stats, "v2x": {k: len(v) for k, v in msgs.items()}, "rsu": rsu, "sha256": sha}
    atomic_write(out / "done" / f"{sid}.json", lambda w: w.write(json.dumps(done).encode()))
    return f"{sid}: {n} temiz kayit, {s:.0f} s ({n / max(s, .1):.0f} kayit/s)"


def _write_csv(path, rows, fields):
    def w(fp):
        import io
        t = io.TextIOWrapper(fp, encoding="utf-8", newline="")
        c = csv.DictWriter(t, fieldnames=fields)
        c.writeheader()
        c.writerows(rows)
        t.flush()
        t.detach()
    atomic_write(path, w)


def build(a):
    plan = {r["scenario_id"]: r for r in read_csv(a.plan)}
    cfg = {"conditions": a.conditions, "arms": a.arms, "seed": a.seed, "inject_seed": a.inject_seed, "attack_model": a.attack_model, "rules": a.rules,
           "preset": a.preset, "plan_sha256": hashlib.sha256(a.plan.read_bytes()).hexdigest(), "params": PARAMS, "v2x": v2x.V2X, "rsu": a.rsu,
           "multipliers": {c: CONDITIONS[c] for c in a.conditions}}
    from visibility import shard_of
    k, nsh = shard_of(a.shard)
    files = {f.name.split(".")[0]: f for i, f in enumerate(sorted((a.root / "scene").glob("*.scene.jsonl.xz"))) if i % nsh == k}
    if not files:
        sys.exit("sahne yok")
    for what, miss in (("planda yok", [s for s in files if s not in plan]),
                       ("gorunurluk eksik (once visibility.py build)", [s for s in files if not (a.root / "vis" / f"{s}.npz").exists()])):
        if miss:
            sys.exit(f"{what}: {len(miss)} sahne, {miss[:3]}")
    (a.out / "done").mkdir(parents=True, exist_ok=True)
    cp = a.out / "config.json"
    if cp.exists() and json.loads(cp.read_text()) != cfg:
        sys.exit(f"DUR: {a.out} baska parametre ya da planla yazilmis; yeni dizin ver")
    if not cp.exists():
        atomic_write(cp, lambda w: w.write(json.dumps(cfg, indent=1).encode()))
    todo = [s for s in files if not (a.out / "done" / f"{s}.json").exists()]
    print(f"{len(files)} sahne, {len(todo)} islenecek", flush=True)
    with Pool(a.workers, maxtasksperchild=1) as pool:                     # sahne basina taze surec: bellek birikmez
        for m in pool.imap_unordered(_build, [(files[s], a.root, a.out, cfg, plan[s]) for s in todo]):
            print(m, flush=True)
    done = [json.loads(p.read_text()) for p in sorted((a.out / "done").glob("*.json"))]
    for key in done[0]["manifest"]:
        _write_csv(a.out / key / "wire" / "manifest.csv", [d["manifest"][key] for d in done], MANIFEST_FIELDS)
    rows = [r for d in done for r in d["stats"]]
    _write_csv(a.out / "stats.csv", rows, list(rows[0]))
    if a.rsu:
        cov = [r for d in done for r in d["rsu"]["coverage"]]
        _write_csv(a.out / "rsu_coverage.csv", cov, list(cov[0]))
    sums = sorted((p, h) for d in done for p, h in d["sha256"].items())
    atomic_write(a.out / "SHA256SUMS", lambda w: w.write("".join(f"{h}  {p}\n" for p, h in sums).encode()))
    if len(plan) > len(done):
        print(f"UYARI: plandaki {len(plan)} sahnenin {len(done)} tanesi uretildi; siniflar dengeli olmayabilir")
    print(f"BITTI: {a.out}")


def _ldm(a):
    f, out, preset = a
    recs = read_scenario(f)
    rows, ids = ldm_view(recs, [x["trueStationID"] for x in iter_public(ann_path(f))])
    write_scenario(out / f.name, rows, ids, preset)
    return scenario_id(f)


def ldm(a):
    files = scenario_files(a.data)
    if not files or a.data.name != "wire":
        sys.exit(f"wire dizini degil ya da bos: {a.data}")
    out = a.data.parent / "ldm"
    out.mkdir(exist_ok=True)
    newest = lambda p: max(p.stat().st_mtime, ann_path(p).stat().st_mtime)
    todo = [f for f in files if not (ann_path(out / f.name).exists() and min((out / f.name).stat().st_mtime, ann_path(out / f.name).stat().st_mtime) >= newest(f))]
    with Pool(a.workers) as pool:
        for _ in pool.imap_unordered(_ldm, [(f, out, a.preset) for f in todo]):
            pass
    shutil.copy(a.data / "manifest.csv", out / "manifest.csv")
    print(f"{len(files)} senaryo, {len(todo)} kuruldu -> {out}")


def add_rsu(a):
    """<hucre>/wire + <kosul>/RSU/wire -> <hucre>rsu/wire. RSU cekirdekte olmadigi icin tahmin birimi degildir."""
    src = a.data.parent.parent.parent / "RSU" / "wire"
    out = a.data.parent.with_name(a.data.parent.name + "rsu") / "wire"
    files, man = scenario_files(a.data), {r["scenario_id"]: r for r in read_csv(a.data / "manifest.csv")}
    miss = [f.name for f in files if not (src / f.name).exists()]
    if a.data.name != "wire" or not files or miss:
        sys.exit(f"DUR: {a.data} wire dizini degil ya da RSU kaydi eksik ({len(miss)}); build --rsu ile kurulmali")
    if out.exists():
        sys.exit(f"DUR: {out} var")
    out.mkdir(parents=True)
    for f in files:
        rows = [(r, x["trueStationID"]) for g in (f, src / f.name) for r, x in zip(read_scenario(g), iter_public(ann_path(g)))]
        rows.sort(key=lambda x: x[0]["timestep"])                          # kararli: ana kayitlarin tik ici sirasi korunur, RSU sonda
        w, t = [r for r, _ in rows], [t for _, t in rows]
        write_scenario(out / f.name, w, t, a.preset)
        man[scenario_id(f)].update(cell_counts(w, t))
    _write_csv(out / "manifest.csv", [man[scenario_id(f)] for f in files], MANIFEST_FIELDS)
    print(f"{len(files)} senaryo -> {out}")


def mix(a):
    asg = read_csv(a.assignment)
    rows = [{"scenario_id": r["scenario_id"], "split": r["split"], "condition": r["condition"] or a.test_condition} for r in asg]
    if any((r["split"] == "test") != (not r["condition"]) for r in asg):
        sys.exit("DUR: atamada yalniz test satirinin kosulu bos olabilir")
    links, man = {}, []
    for c in sorted({r["condition"] for r in rows}):
        d = (a.data / c / a.arm / a.cell / a.view).resolve()
        if not (d / "manifest.csv").exists():
            sys.exit(f"DUR: {d}/manifest.csv yok")
        files, m = {scenario_id(f): f for f in scenario_files(d)}, {r["scenario_id"]: r for r in read_csv(d / "manifest.csv")}
        if set(files) != {r["scenario_id"] for r in rows} or set(m) != set(files):
            sys.exit(f"DUR: {d} ile atama ayni sahneleri icermiyor")
        for r in rows:
            if r["condition"] == c:
                f = files[r["scenario_id"]]
                links.update({f.name: f, ann_path(f).name: ann_path(f)})
                man.append(m[r["scenario_id"]])
    if a.out.exists():
        sys.exit(f"DUR: {a.out} var; onbellekler dizin yoluna bagli, yeni dizin ver")
    tmp = a.out.with_name(a.out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for n, f in links.items():
        (tmp / n).symlink_to(f)
    _write_csv(tmp / "manifest.csv", sorted(man, key=lambda r: r["scenario_id"]), MANIFEST_FIELDS)
    _write_csv(tmp / "mixed.csv", rows, ["scenario_id", "split", "condition"])
    tmp.rename(a.out)                                                     # yarim dizin asil adla gorunmez
    print(f"{len(rows)} senaryo -> {a.out}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--root", type=Path, required=True)
    b.add_argument("--plan", type=Path, required=True, help="sensor_plan.py attacks ciktisi")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(MAIN_CONDITIONS))
    b.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    b.add_argument("--seed", type=int, default=2026, help="algi ve donanim tohumu; plandaki --hw-seed ile ayni olmali")
    b.add_argument("--inject-seed", type=int, default=42)
    b.add_argument("--attack-model", choices=ATTACK_MODELS, default="v4")
    b.add_argument("--rules", choices=RULE_SETS, default="ts103324")
    b.add_argument("--rsu", action="store_true", help="RSU akisini da yaz (ikinci deney)")
    b.add_argument("--shard", default="0/1", help="K/N: yalniz sirali sahnelerden i %% N == K olanlar; config.json parcadan bagimsiz")
    u = sub.add_parser("rsu")
    u.add_argument("--data", type=Path, required=True)
    m = sub.add_parser("ldm")
    m.add_argument("--data", type=Path, required=True)
    x = sub.add_parser("mix")
    x.add_argument("--data", type=Path, required=True, help="build ciktisi")
    x.add_argument("--assignment", type=Path, required=True, help="sensor_plan.py conditions ciktisi")
    x.add_argument("--out", type=Path, required=True)
    x.add_argument("--arm", choices=ARMS, default="MIX")
    x.add_argument("--cell", choices=CELLS + tuple(f"{c}rsu" for c in CELLS), default="n38")
    x.add_argument("--view", choices=("ldm", "wire"), default="ldm")
    x.add_argument("--test-condition", choices=list(CONDITIONS), default="day")
    for q in (b, m, u):
        q.add_argument("--workers", type=int, default=4)
        q.add_argument("--preset", type=int, default=6, help="xz duzeyi")
    a = p.parse_args(argv)
    {"build": build, "ldm": ldm, "mix": mix, "rsu": add_rsu}[a.cmd](a)


if __name__ == "__main__":
    main()
