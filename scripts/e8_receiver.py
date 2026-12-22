"""
E8 alici-tarafi olcu: dedektorun birim kararlari (pred_units_<model>.csv.gz) aliciya uygulanir —
gondereni o pencerede 'saldirgan' isaretlenen mesajlar atilir. Annotation (yalniz OLCUM) ile:
  ghost_accept      saldirgan nesnelerin (isMalicious) kabul edilen orani        (dusuk iyi)
  attack_msg_accept saldiri etiketli mesajlarin kabul edilen orani               (dusuk iyi)
  benign_obj_loss   DURUST gondericilerin (benign etiketli mesaj) nesnelerinin atilan orani (yanlis alarm bedeli;
                    saldirgan mesajindaki gercek/bayat nesneler burada sayilmaz)
Saldiri tipine gore kirilir (v3 manifest). Detektorsuz taban: hepsi kabul (accept=1, loss=0).

  python scripts/e8_receiver.py --v3 D/v3 --pred R/pred_units_LightGBM.csv.gz [--pred ...] --out results_r1/e8_receiver.csv
"""
import argparse, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from annotations import ann_path, iter_public

STRIDE = 10


def receiver_metrics(v3: Path, pred: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    flag = {(s, int(st), int(w)): int(p) for s, st, w, p in
            pred[["scenario_id", "station_id", "window", "y_pred"]].itertuples(index=False)}
    att = dict(zip(manifest["scenario_id"], manifest["attack_type"]))
    acc = defaultdict(lambda: defaultdict(float))
    for sid in sorted(pred["scenario_id"].unique()):
        a = att.get(sid, "?")
        for ann in iter_public(ann_path(v3 / f"{sid}.jsonl")):
            w = (ann["timestep"] + STRIDE - 1) // STRIDE
            dropped = flag.get((sid, ann["stationID"], w), 0) == 1
            c = acc[a]
            if ann["label"] != "benign":
                c["attack_msgs"] += 1
                c["attack_msgs_accepted"] += not dropped
            honest = ann["label"] == "benign"
            for o in ann["objects"]:
                if o["isMalicious"]:
                    c["mal_objs"] += 1
                    c["mal_objs_accepted"] += not dropped
                elif honest:
                    c["benign_objs"] += 1
                    c["benign_objs_dropped"] += dropped
    rows = []
    for a, c in sorted(acc.items()):
        rows.append({"attack_type": a,
                     "ghost_accept": c["mal_objs_accepted"] / c["mal_objs"] if c["mal_objs"] else float("nan"),
                     "attack_msg_accept": c["attack_msgs_accepted"] / c["attack_msgs"] if c["attack_msgs"] else float("nan"),
                     "benign_obj_loss": c["benign_objs_dropped"] / c["benign_objs"] if c["benign_objs"] else float("nan"),
                     "n_mal_objs": int(c["mal_objs"]), "n_attack_msgs": int(c["attack_msgs"]),
                     "n_benign_objs": int(c["benign_objs"])})
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--v3", type=Path, required=True)
    p.add_argument("--pred", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    man = pd.read_csv(a.v3 / "manifest.csv")
    outs = []
    for f in a.pred:
        r = receiver_metrics(a.v3, pd.read_csv(f), man)
        r.insert(0, "model", f.name[len("pred_units_"):-len(".csv.gz")])
        r.insert(0, "run", f.parent.name)
        outs.append(r)
    t = pd.concat(outs, ignore_index=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out, index=False)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
