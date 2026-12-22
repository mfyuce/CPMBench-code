"""
K9 plani: v3_t3fix manifestinden 8 sinifli plan (7 + object_removal). Her siniftan rastgele 9 senaryo (saldirili siniflarda her
orandan 3) object_removal'a cevrilir; siniflar 63'er senaryo olur. Cevrilmeyen senaryolarin tipi, orani ve tohumu ayni kalir, yani
inject_offline ayni temiz akistan ayni dosyayi uretir (`--check` bunu bayt bayt denetler). Senaryo bolmesi (kimlikten) degismez.

  python scripts/mk_k9_plan.py --manifest D/v3_t3fix/manifest.csv --out N/k9_plan.csv
  python scripts/mk_k9_plan.py --manifest D/v3_t3fix/manifest.csv --out N/k9_plan.csv --check D/v3_t3fix N/v3_rm
"""
import argparse
import csv
import filecmp
import random
import sys
from collections import defaultdict
from pathlib import Path

RATIOS = [0.125, 0.25, 0.5]
NEW = "object_removal"


def make(rows, per_ratio=3, seed=2026):
    rng, groups = random.Random(seed), defaultdict(list)
    for r in sorted(rows, key=lambda r: r["scenario_id"]):
        groups[(r["attack_type"], float(r["attacker_ratio"]))].append(r["scenario_id"])
    new = {}
    for (att, ratio), sids in sorted(groups.items()):
        if att == "benign_only":                                # oran yok: uc orana esit dagit
            for i, s in enumerate(rng.sample(sids, per_ratio * len(RATIOS))):
                new[s] = RATIOS[i % len(RATIOS)]
        else:
            new.update({s: ratio for s in rng.sample(sids, per_ratio)})
    return [{"scenario_id": r["scenario_id"], "attack_type": NEW if r["scenario_id"] in new else r["attack_type"],
             "attacker_ratio": new.get(r["scenario_id"], float(r["attacker_ratio"]))}
            for r in sorted(rows, key=lambda r: r["scenario_id"])]


def check(plan, base: Path, out: Path):
    """Cevrilmeyen her senaryo (yayimlanan + annotation) base ile bayt bayt ayni; cevrilenler farkli."""
    same = 0
    for r in plan:
        for ext in (".jsonl", ".ann.jsonl"):
            eq = filecmp.cmp(base / (r["scenario_id"] + ext), out / (r["scenario_id"] + ext), shallow=False)
            if eq == (r["attack_type"] == NEW):
                sys.exit(f"HATA {r['scenario_id']}{ext}: {'degismemis' if eq else 'degismis'} ({r['attack_type']})")
        same += r["attack_type"] != NEW
    if not same:
        sys.exit("HATA: karsilastirilan senaryo yok")
    print(f"{same} senaryo birebir, {len(plan) - same} senaryo {NEW}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check", type=Path, nargs=2, metavar=("BASE", "YENI"))
    a = p.parse_args(argv)
    if a.check:
        with open(a.out) as f:
            return check(list(csv.DictReader(f)), *a.check)
    with open(a.manifest) as f:
        rows = make(list(csv.DictReader(f)))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scenario_id", "attack_type", "attacker_ratio"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} senaryo, {sum(r['attack_type'] == NEW for r in rows)} {NEW}")


if __name__ == "__main__":
    main()
