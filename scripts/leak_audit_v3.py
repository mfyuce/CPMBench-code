"""
Sizinti denetimi (E2 kabul olcutu): v3 YAYIMLANAN kayitlarin ham alanlarinin her biri tek basina (tek esik)
bir saldiriyi benign'den ne kadar ayiriyor? Mesaj duzeyi AUC (max(AUC, 1-AUC)). Etiket yalniz .ann.jsonl'den.
Yuksek AUC iki sey olabilir: (a) uretim izi (kabul edilemez), (b) saldirinin kendisinin dogal etkisi
(or. hayalet nesne -> nesne sayisi artar). Rapor yorumlanmali.

  python scripts/leak_audit_v3.py --v3 D/v3 --n 120 --out results_r1/leak_audit_v3.csv
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from annotations import ann_path, iter_public, scenario_files


def msg_fields(r):
    vd = r["stationDataContainer"]["vehicleData"]
    rp = r["managementContainer"]["referencePosition"]
    ob = r["perceivedObjects"]
    f = {"stationID": r["stationID"], "generationDeltaTime": r["generationDeltaTime"],
         "gdt_eq_mc": float(r["generationDeltaTime"] == r["managementContainer"]["generationDeltaTime"]),
         "mc_station_eq": float(r["stationID"] == r["managementContainer"]["stationID"]),
         "lat": rp["latitude"], "lon": rp["longitude"], "alt": rp["altitude"],
         "numberOfPerceivedObjects": r["numberOfPerceivedObjects"], "n_obj_list": len(ob),
         "n_sensors": len(r.get("sensors", []))}
    f.update({f"vd_{k}": v for k, v in vd.items()})
    for k in ("objectID", "xDistance", "yDistance", "zDistance", "xSpeed", "ySpeed", "detectionConfidence"):
        v = [o[k] for o in ob]
        f[f"obj_{k}_min"] = min(v) if v else 0.0
        f[f"obj_{k}_max"] = max(v) if v else 0.0
    f["obj_dist_max"] = max((np.hypot(o["xDistance"], o["yDistance"]) for o in ob), default=0.0)
    f["obj_conf_round3"] = float(all(round(o["detectionConfidence"], 3) == o["detectionConfidence"] for o in ob))
    f["obj_class_unknown"] = sum(o["objectClassification"] == "unknown" for o in ob)
    f["obj_extra_keys"] = sum(len(o) for o in ob) - 8 * len(ob)
    f["rec_keys"] = len(r)
    return f


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--v3", type=Path, required=True)
    p.add_argument("--n", type=int, default=120)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    man = pd.read_csv(a.v3 / "manifest.csv").set_index("scenario_id")
    rows = []
    rng = np.random.default_rng(0)
    files = scenario_files(a.v3)
    for f in rng.choice(files, size=min(a.n, len(files)), replace=False):
        sid = Path(f).name[:-6]
        for r, ann in zip(iter_public(f), iter_public(ann_path(f))):
            if r["timestep"] % 5:
                continue
            d = msg_fields(r)
            d["label"] = ann["label"]
            d["scen_attack"] = man.loc[sid, "attack_type"]
            rows.append(d)
    df = pd.DataFrame(rows)
    feats = [c for c in df.columns if c not in ("label", "scen_attack")]
    out = []
    for att in sorted(set(df.label) - {"benign"}):
        sub = df[df.label.isin(["benign", att])]
        y = (sub.label == att).values
        for c in feats:
            x = sub[c].astype(float).values
            if np.nanstd(x) == 0:
                auc = 0.5
            else:
                auc = roc_auc_score(y, x)
                auc = max(auc, 1 - auc)
            out.append({"attack": att, "field": c, "auc": round(float(auc), 4)})
    t = pd.DataFrame(out).sort_values(["attack", "auc"], ascending=[True, False])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out, index=False)
    print(t.groupby("attack").head(5).to_string(index=False))


if __name__ == "__main__":
    main()
