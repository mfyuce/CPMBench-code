"""
Yayimlanan CPM kaydi ile etiket/oracle annotation'inin ayrimi (E0c, veri v3).

Yayimlanan kayit (`<sid>.jsonl`): alicinin gorebilecegi alanlar. Etiket ve oracle alanlari
(`label`, nesne `groundTruthID`/`isMalicious`/`attackType`, Sybil'in gercek gondereni)
`<sid>.ann.jsonl` dosyasinda, ayni sirada. Anahtar (timestep, stationID) dosyada tekil.

`read_scenario` geriye uyumlu: annotation dosyasi yoksa (eski veri) alanlar satir icindedir.
Dosya adi `.xz` ile bitiyorsa (`<sid>.jsonl.xz`, sensor deneyi) okuma ve yazma dogrudan sikistirilmis yapilir.
"""

import csv
import json
import lzma
from functools import lru_cache
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

RECORD_PRIVATE = ("label", "removedObjects", "aliasIDs")
OBJECT_PRIVATE = ("groundTruthID", "isMalicious", "attackType")


def scenario_id(path: Path) -> str:
    """`s00000.jsonl` ya da `s00000.jsonl.xz` -> `s00000`."""
    n = Path(path).name.removesuffix(".xz")
    if not n.endswith(".jsonl"):
        raise ValueError(f"senaryo dosyasi degil: {path}")
    return n[: -len(".jsonl")]


def scenario_path(dataset_dir: Path, sid: str) -> Path:
    """Senaryonun var olan dosyasi (`.jsonl`, yoksa `.jsonl.xz`); ikisi de yoksa `.jsonl` yolu."""
    p = Path(dataset_dir) / f"{sid}.jsonl"
    z = p.with_name(p.name + ".xz")
    return z if z.exists() and not p.exists() else p


def ann_path(public_path: Path) -> Path:
    p = Path(public_path)
    return p.with_name(f"{scenario_id(p)}.ann.jsonl" + (".xz" if p.name.endswith(".xz") else ""))


def _open(path: Path, mode: str, name: Path, preset: int = 6):
    """name: asil ad (gecici dosyada da sikistirmayi o belirler)."""
    if name.name.endswith(".xz"):
        return lzma.open(path, mode + "t", encoding="utf-8", **({"preset": preset} if mode == "w" else {}))
    return open(path, mode)


def split_record(rec: dict, true_station_id: Optional[int] = None) -> Tuple[dict, dict]:
    """Tam kayit -> (yayimlanan, annotation). Girdiyi degistirmez."""
    pub = {k: v for k, v in rec.items() if k not in RECORD_PRIVATE}
    pub["perceivedObjects"] = [
        {k: v for k, v in o.items() if k not in OBJECT_PRIVATE} for o in rec["perceivedObjects"]
    ]
    ann = {
        "timestep": rec["timestep"],
        "stationID": rec["stationID"],
        "label": rec.get("label", "benign"),
        "trueStationID": rec["stationID"] if true_station_id is None else true_station_id,
        "objects": [
            {"objectID": o["objectID"],
             "groundTruthID": o.get("groundTruthID"),
             "isMalicious": bool(o.get("isMalicious", False)),
             "attackType": o.get("attackType")}
            for o in rec["perceivedObjects"]
        ],
    }
    if rec.get("removedObjects"):                # yalniz T7; diger annotation dosyalari ayni kalir
        ann["removedObjects"] = rec["removedObjects"]
    if rec.get("aliasIDs"):                      # yalniz T8b
        ann["aliasIDs"] = rec["aliasIDs"]
    return pub, ann


def merge_record(pub: dict, ann: dict) -> dict:
    """(yayimlanan, annotation) -> tam kayit (eski sema; gecis donemi okuyuculari icin)."""
    if (pub["timestep"], pub["stationID"]) != (ann["timestep"], ann["stationID"]):
        raise ValueError(f"annotation hizasi bozuk: {(pub['timestep'], pub['stationID'])} != "
                         f"{(ann['timestep'], ann['stationID'])}")
    if len(pub["perceivedObjects"]) != len(ann["objects"]):
        raise ValueError("annotation nesne sayisi uyusmuyor")
    rec = dict(pub)
    rec["label"] = ann["label"]
    if ann.get("removedObjects"):
        rec["removedObjects"] = ann["removedObjects"]
    if ann.get("aliasIDs"):
        rec["aliasIDs"] = ann["aliasIDs"]
    rec["perceivedObjects"] = []
    for o, a in zip(pub["perceivedObjects"], ann["objects"]):
        if o["objectID"] != a["objectID"]:
            raise ValueError("annotation nesne sirasi bozuk")
        m = dict(o)
        m["groundTruthID"] = a["groundTruthID"]
        m["isMalicious"] = a["isMalicious"]
        m["attackType"] = a["attackType"]
        rec["perceivedObjects"].append(m)
    return rec


def write_scenario(public_path: Path, records: List[dict], true_station_ids: Optional[List[int]] = None, preset: int = 6):
    """Tam kayitlari yayimlanan + annotation cifti olarak yazar (atomik: .tmp -> rename)."""
    public_path = Path(public_path)
    ap = ann_path(public_path)
    seen = set()
    tp, ta = public_path.with_name(public_path.name + ".tmp"), ap.with_name(ap.name + ".tmp")
    with _open(tp, "w", public_path, preset) as fp, _open(ta, "w", ap, preset) as fa:
        for i, rec in enumerate(records):
            key = (rec["timestep"], rec["stationID"])
            if key in seen:
                raise ValueError(f"(timestep, stationID) tekil degil: {key}")
            seen.add(key)
            pub, ann = split_record(rec, None if true_station_ids is None else true_station_ids[i])
            fp.write(json.dumps(pub) + "\n")
            fa.write(json.dumps(ann) + "\n")
    tp.replace(public_path)
    ta.replace(ap)


def iter_public(public_path: Path) -> Iterator[dict]:
    with _open(public_path, "r", Path(public_path)) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def hold_sensors(recs) -> Iterator[dict]:
    """Alicinin hafizasi: sensor listesi tasimayan mesaja (ETSI akisinda liste ~1 s'de bir gider) o istasyonun son ilan ettigi liste eklenir.
    Liste tasiyan kayit (R1'in hepsi) aynen gecer. Kayitlar zaman sirasinda olmali."""
    last = {}
    for r in recs:
        if "sensors" in r:
            last[r["stationID"]] = r["sensors"]
        elif r["stationID"] in last:
            r = dict(r, sensors=last[r["stationID"]])
        yield r


def read_scenario(path: Path) -> List[dict]:
    """Senaryo kayitlari (tam sema), alicinin gordugu haliyle (hold_sensors). Annotation varsa birlestirir, yoksa satir ici alanlar (eski veri)."""
    path = Path(path)
    ap = ann_path(path)
    pubs = list(hold_sensors(iter_public(path)))
    if not ap.exists():
        return pubs
    anns = list(iter_public(ap))
    if len(anns) != len(pubs):
        raise ValueError(f"{ap.name}: {len(anns)} annotation, {len(pubs)} kayit")
    return [merge_record(p, a) for p, a in zip(pubs, anns)]


@lru_cache(maxsize=64)
def _manifest_core(path: str, mtime: float) -> dict:
    with open(path) as f:
        return {r["scenario_id"]: {int(x) for x in (r.get("core_ids") or "").split()} for r in csv.DictReader(f)}


def core_stations(public_path: Path) -> Optional[set]:
    """Tahmin birimi sayilacak istasyon kimlikleri (S1 4.3): gercek gondereni cekirdekte olanlar, Sybil takma adlari dahil.
    Cekirdek tanimsizsa (R1 verisi) None: butun istasyonlar sayilir. Sensor verisinde (`.xz`) manifesto eksikse hata."""
    p = Path(public_path)
    m = p.parent / "manifest.csv"
    if not m.exists():
        if p.name.endswith(".xz"):
            raise FileNotFoundError(f"{m} yok: cekirdek araclar bilinmiyor (sensor_pipeline.py build bitmemis olabilir)")
        return None
    core = _manifest_core(str(m), m.stat().st_mtime)
    if scenario_id(p) not in core and any(core.values()):
        raise ValueError(f"{m}: {scenario_id(p)} satiri yok")
    ids = core.get(scenario_id(p))
    return {a["stationID"] for a in iter_public(ann_path(p)) if a["trueStationID"] in ids} if ids else None


def scenario_files(dataset_dir: Path) -> List[Path]:
    """Yayimlanan senaryo dosyalari (annotation dosyalari haric)."""
    d = Path(dataset_dir)
    files = sorted(p for g in ("*.jsonl", "*.jsonl.xz") for p in d.glob(g) if not scenario_id(p).endswith(".ann"))
    if len({scenario_id(p) for p in files}) != len(files):
        raise ValueError(f"{d}: ayni senaryonun hem .jsonl hem .jsonl.xz dosyasi var")
    return files
