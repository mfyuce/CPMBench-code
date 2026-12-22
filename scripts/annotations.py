"""
Yayimlanan CPM kaydi ile etiket/oracle annotation'inin ayrimi (E0c, veri v3).

Yayimlanan kayit (`<sid>.jsonl`): alicinin gorebilecegi alanlar. Etiket ve oracle alanlari
(`label`, nesne `groundTruthID`/`isMalicious`/`attackType`, Sybil'in gercek gondereni)
`<sid>.ann.jsonl` dosyasinda, ayni sirada. Anahtar (timestep, stationID) dosyada tekil.

`read_scenario` geriye uyumlu: annotation dosyasi yoksa (eski veri) alanlar satir icindedir.
"""

import json
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

RECORD_PRIVATE = ("label", "removedObjects")
OBJECT_PRIVATE = ("groundTruthID", "isMalicious", "attackType")


def ann_path(public_path: Path) -> Path:
    p = Path(public_path)
    return p.with_name(p.name[: -len(".jsonl")] + ".ann.jsonl")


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


def write_scenario(public_path: Path, records: List[dict], true_station_ids: Optional[List[int]] = None):
    """Tam kayitlari yayimlanan + annotation cifti olarak yazar (atomik: .tmp -> rename)."""
    public_path = Path(public_path)
    ap = ann_path(public_path)
    seen = set()
    tp, ta = public_path.with_suffix(".jsonl.tmp"), ap.with_suffix(".jsonl.tmp")
    with open(tp, "w") as fp, open(ta, "w") as fa:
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
    with open(public_path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_scenario(path: Path) -> List[dict]:
    """Senaryo kayitlari (tam sema). Annotation varsa birlestirir, yoksa satir ici alanlar (eski veri)."""
    path = Path(path)
    ap = ann_path(path)
    pubs = list(iter_public(path))
    if not ap.exists():
        return pubs
    anns = list(iter_public(ap))
    if len(anns) != len(pubs):
        raise ValueError(f"{ap.name}: {len(anns)} annotation, {len(pubs)} kayit")
    return [merge_record(p, a) for p, a in zip(pubs, anns)]


def scenario_files(dataset_dir: Path) -> List[Path]:
    """Yayimlanan senaryo dosyalari (annotation dosyalari haric)."""
    return sorted(p for p in Path(dataset_dir).glob("*.jsonl") if not p.name.endswith(".ann.jsonl"))
