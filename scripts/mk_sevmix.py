"""
Y3 = b : karisik siddetli veri. Ayni plan (tip/oran) ve ayni enjeksiyon tohumuyla uretilmis v3_sev05 / v3 /
v3_sev20 surumlerinden, her senaryo icin tek siddet (0.5 / 1 / 2, saldirili senaryolarda dengeli, sabit tohum) secilir ve dosyalari
sembolik bag olarak toplanir. Senaryo kimlikleri ayni oldugu icin bolmeler v3 ile ayni; GNN onbellegi baglari cozdugu icin yeniden
kullanilir.

  python scripts/mk_sevmix.py --e1 WORK/e1_v3 --out WORK/e1_v3/v3_sevmix
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SRC = {0.5: "v3_sev05", 1.0: "v3", 2.0: "v3_sev20"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--e1", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--src", nargs=3, default=list(SRC.values()), help="siddet 0.5 / 1 / 2 surumlerinin dizin adlari")
    a = p.parse_args(argv)
    SRC.update(zip((0.5, 1.0, 2.0), a.src))
    man = {s: pd.read_csv(a.e1 / d / "manifest.csv").set_index("scenario_id") for s, d in SRC.items()}
    base = man[1.0]
    for s, m in man.items():
        assert (m.index == base.index).all() and (m["attack_type"] == base["attack_type"]).all(), s
    rng = np.random.default_rng(a.seed)
    att = base.index[base["attack_type"] != "benign_only"]
    sev = pd.Series(1.0, index=base.index)
    sev[att] = rng.permutation(np.resize(list(SRC), len(att)))
    a.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for sid, s in sev.items():
        src = a.e1 / SRC[s]
        for suf in (".jsonl", ".ann.jsonl"):
            f = src / f"{sid}{suf}"
            if f.exists():
                (a.out / f.name).symlink_to(f.resolve())
        rows.append(man[s].loc[sid].to_dict() | {"scenario_id": sid})
    pd.DataFrame(rows)[["scenario_id"] + list(base.columns)].to_csv(a.out / "manifest.csv", index=False)
    print(sev[att].value_counts().to_dict(), len(sev))


if __name__ == "__main__":
    main()
