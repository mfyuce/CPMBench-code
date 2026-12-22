"""
CPM JSONL dosyalarindan ML feature vektoru cikarir.

Cross-vehicle consistency: ayni timestep'te ayni nesneyi bildiren araçlar
arasinda pozisyon uyumu → ghost/replay/sybil tespiti icin kritik.
"""

import hashlib
import json
import pickle
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import tqdm

from world_frame import MATCHING, consistency_for_records, matching_tag
from annotations import core_stations, read_scenario, scenario_files

ATTACK_TYPES = [
    "ghost_vehicle",
    "position_falsification",
    "object_pos_falsification",
    "replay",
    "sybil",
    "coordinated_fdi",
]

# benign=0, herhangi saldiri=1 (binary)
LABEL_BIN = {"benign": 0}
LABEL_BIN.update({a: 1 for a in ATTACK_TYPES})

# 7-sinif (multi-class)
LABEL_MC = {"benign": 0, "ghost_vehicle": 1, "position_falsification": 2,
             "object_pos_falsification": 3, "replay": 4, "sybil": 5,
             "coordinated_fdi": 6, "object_removal": 7,
             "object_speed_inconsistent": 8, "object_speed_consistent": 8}

FEATURE_COLS = [
    # Ego vehicle (5)
    "speed", "heading_sin", "heading_cos", "acceleration", "vehicle_len",
    # Algilanan nesneler — sayi (1)
    "num_objects",
    # Mesafe istatistikleri (4)
    "mean_dist", "std_dist", "max_dist", "min_dist",
    # Hiz istatistikleri (3)
    "mean_obj_speed", "std_obj_speed", "max_obj_speed",
    # Guven skoru (2)
    "mean_confidence", "min_confidence",
    # Nesne tipi dagilimi (2)
    "ratio_vehicles", "ratio_unknown",
    # Cross-vehicle consistency (3)  ← saldiri tespitinin anahtari
    "mean_agreement", "min_agreement", "pos_variance",
]


def set_feature_set(name: str):
    """E4: 'plaus' -> FEATURE_COLS'a PLAUS_COLS eklenir (yerinde; train_eval ayni listeyi kullanir)."""
    from plausibility import PLAUS_COLS
    if name not in ("base", "plaus"):
        raise ValueError(name)
    MATCHING["features"] = name
    del FEATURE_COLS[20:]
    if name == "plaus":
        FEATURE_COLS.extend(PLAUS_COLS)


def _compute_consistency(records: List[dict]) -> Dict[tuple, dict]:
    """(scenario_id, timestep) basina tutarlilik; tek kaynak: world_frame (ortak dunya cercevesi)."""
    return consistency_for_records(records)


def _extract_row(rec: dict, consistency: Dict[tuple, dict], plaus: Optional[dict] = None) -> dict:
    vd = rec["stationDataContainer"]["vehicleData"]
    objs = rec["perceivedObjects"]
    sid = rec["scenarioID"]
    ts = rec["timestep"]
    st = rec["stationID"]
    n = len(objs)

    dists = [np.sqrt(o["xDistance"] ** 2 + o["yDistance"] ** 2) for o in objs]
    speeds = [np.sqrt(o["xSpeed"] ** 2 + o["ySpeed"] ** 2) for o in objs]
    confs = [o["detectionConfidence"] for o in objs]

    cons = consistency.get((sid, ts, st), {})

    row = {
        # Meta (feature olarak kullanilmaz, split icin)
        "scenario_id": sid,
        "timestep": ts,
        "station_id": st,
        # --- Ego vehicle (5) ---
        "speed": vd["speed"],
        "heading_sin": np.sin(np.radians(vd["heading"])),
        "heading_cos": np.cos(np.radians(vd["heading"])),
        "acceleration": vd["acceleration"],
        "vehicle_len": vd["length"],
        # --- Nesne sayisi (1) ---
        "num_objects": n,
        # --- Mesafe (4) ---
        "mean_dist": float(np.mean(dists)) if dists else 0.0,
        "std_dist": float(np.std(dists)) if dists else 0.0,
        "max_dist": float(np.max(dists)) if dists else 0.0,
        "min_dist": float(np.min(dists)) if dists else 0.0,
        # --- Hiz (3) ---
        "mean_obj_speed": float(np.mean(speeds)) if speeds else 0.0,
        "std_obj_speed": float(np.std(speeds)) if speeds else 0.0,
        "max_obj_speed": float(np.max(speeds)) if speeds else 0.0,
        # --- Guven (2) ---
        "mean_confidence": float(np.mean(confs)) if confs else 0.0,
        "min_confidence": float(np.min(confs)) if confs else 0.0,
        # --- Tip (2) ---
        "ratio_vehicles": sum(1 for o in objs if o["objectClassification"] == "vehicle") / max(n, 1),
        "ratio_unknown": sum(1 for o in objs if o["objectClassification"] == "unknown") / max(n, 1),
        # --- Cross-vehicle consistency (3) ---
        "mean_agreement": cons.get("mean_agreement", 1.0),
        "min_agreement": cons.get("min_agreement", 1.0),
        "pos_variance": cons.get("pos_variance", 0.0),
        # --- Label ---
        "label_str": rec["label"],
        "label_bin": LABEL_BIN.get(rec["label"], 1),
        "label_mc": LABEL_MC.get(rec["label"], 0),
    }
    if plaus is not None:
        from plausibility import PLAUS_COLS
        row.update(zip(PLAUS_COLS, plaus.get((ts, st), [0.0] * len(PLAUS_COLS))))
    return row


def _dataset_cache_key(dataset_dir: Path, max_files: Optional[int]) -> str:
    """Stable hash for a (dataset_dir, max_files) pair. Embeds file count and
    newest mtime so the cache invalidates when the dataset changes."""
    files = scenario_files(dataset_dir)
    if max_files:
        files = files[:max_files]
    n = len(files)
    # denetim 8.5: annotation (.ann.jsonl; etiket) mtime'i da anahtara girer
    from annotations import ann_path
    newest_mtime = max((p.stat().st_mtime for f in files for p in (f, ann_path(f)) if p.exists()), default=0.0)
    payload = f"{matching_tag()}|{dataset_dir.resolve()}|max_files={max_files}|n={n}|mtime={newest_mtime:.3f}"
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


def _rows_for_file(f: Path) -> List[dict]:
    records: List[dict] = read_scenario(f)   # v3: annotation birlestirilir
    if not records:
        return []
    consistency = _compute_consistency(records)
    plaus = None
    if MATCHING["features"] == "plaus":
        from plausibility import plausibility_for_records
        plaus = plausibility_for_records(records)
    rows = [_extract_row(rec, consistency, plaus) for rec in records]
    core = core_stations(f)
    if core is not None:                     # ozellikler butun istasyonlardan, tahmin birimi yalniz cekirdekten (eval_unit)
        for r in rows:
            r["core"] = r["station_id"] in core
    return rows


def load_dataset(
    dataset_dir: Path,
    max_files: Optional[int] = None,
    verbose: bool = True,
    cache_dir: Optional[Path] = None,
    rebuild_cache: bool = False,
    workers: int = 1,
) -> pd.DataFrame:
    """
    dataset/ klasoründeki tüm .jsonl dosyalarini okur, feature matrix doner.
    Bir satir = bir CPM mesaji.

    cache_dir verilirse, ekstraksiyon sonuçlari `<cache_dir>/dataset_<hash>.pkl`
    olarak saklanir; sonraki çağrilar pickle'i load edip dönerler.
    rebuild_cache=True → cache varsa bile yeniden oluştur.
    """
    cache_path: Optional[Path] = None
    if cache_dir is not None:
        key = _dataset_cache_key(dataset_dir, max_files)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"dataset_{key}.pkl"
        if cache_path.exists() and not rebuild_cache:
            t0 = time.time()
            with open(cache_path, "rb") as fp:
                df = pickle.load(fp)
            if verbose:
                print(f"[cache HIT] {cache_path.name} → "
                      f"{len(df):,} rows in {time.time()-t0:.1f}s")
            return df
        if verbose:
            tag = "REBUILD" if rebuild_cache and cache_path.exists() else "MISS"
            print(f"[cache {tag}] will write {cache_path.name} after extraction")

    files = scenario_files(dataset_dir)
    if max_files:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No .jsonl files found in {dataset_dir}")

    # Process per-file: consistency is per-scenario so cross-file comparison
    # is semantically wrong anyway. Processing per-file avoids accumulating
    # millions of raw JSON dicts in memory (GC pressure → system crash).
    if workers > 1:
        # E1+: dosya basina paralel cikarim (fork: MATCHING/ozellik secimi miras alinir)
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as pool:
            parts = pool.imap(_rows_for_file, files, chunksize=1)
            if verbose:
                parts = tqdm.tqdm(parts, total=len(files), desc=f"Reading JSONL x{workers}")
            all_rows = [row for part in parts for row in part]
    else:
        all_rows = []
        it = tqdm.tqdm(files, desc="Reading JSONL") if verbose else files
        for f in it:
            all_rows.extend(_rows_for_file(f))

    if verbose:
        print(f"CPM records: {len(all_rows):,}")

    df = pd.DataFrame(all_rows)

    if cache_path is not None:
        t0 = time.time()
        tmp = cache_path.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as fp:
            pickle.dump(df, fp, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(cache_path)
        if verbose:
            size_mb = cache_path.stat().st_size / (1024 * 1024)
            print(f"[cache WRITE] {cache_path.name} ({size_mb:.1f} MB) "
                  f"in {time.time()-t0:.1f}s")

    return df


def holdout_split(df: pd.DataFrame, meta: pd.DataFrame, col: str, value: str,
                  val_frac: float = 0.15, seed: int = 42):
    """E8 genelleme: test = meta[col] == value olan senaryolar; kalanlar train/val (senaryo duzeyinde)."""
    held = set(meta.loc[meta[col].astype(str) == str(value), "scenario_id"])
    if not held:
        raise ValueError(f"{col}={value} icin senaryo yok")
    rest = np.array(sorted(set(df["scenario_id"]) - held))
    rng = np.random.RandomState(seed)
    rng.shuffle(rest)
    n_val = int(len(rest) * val_frac / (1 - 0.15)) if len(rest) else 0
    val_sc = set(rest[:n_val])
    tr = df[df["scenario_id"].isin(set(rest[n_val:]))].copy()
    va = df[df["scenario_id"].isin(val_sc)].copy()
    te = df[df["scenario_id"].isin(held)].copy()
    return tr, va, te


def scenario_split(
    df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15, seed: int = 42, strata: Optional[dict] = None
):
    """
    Scenario-level train/val/test bolmesi — CPM-level bölme veri sizdirmasina yol açar.
    strata: {scenario_id: katman anahtari} verilirse katmanli bolme (sensor_plan.nested_split); None = eski rastgele bolme.
    """
    if strata is not None:
        from sensor_plan import nested_split
        ids = set(df["scenario_id"])
        if ids != set(strata):
            raise ValueError(f"bolme plani veriyle uyusmuyor: {len(ids ^ set(strata))} senaryo farkli")
        return tuple(df[df["scenario_id"].isin(p)].copy() for p in nested_split(strata, train_frac, val_frac, seed))
    scenarios = np.array(sorted(df["scenario_id"].unique()))
    rng = np.random.RandomState(seed)
    rng.shuffle(scenarios)

    n = len(scenarios)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train_sc = set(scenarios[:n_train])
    val_sc = set(scenarios[n_train: n_train + n_val])
    test_sc = set(scenarios[n_train + n_val:])

    df_train = df[df["scenario_id"].isin(train_sc)].copy()
    df_val = df[df["scenario_id"].isin(val_sc)].copy()
    df_test = df[df["scenario_id"].isin(test_sc)].copy()

    return df_train, df_val, df_test
