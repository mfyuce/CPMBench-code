"""
Y5: E8 varyant verilerinde (v3_sev05, v3_sev20, v3_duty55, v3_mixed) T3 (object_pos_falsification) iceren senaryolari
DUZELTILMIS enjektorle yeniden uretir (Y4); digerleri orijinal dosyalara sembolik baglanti. Parametreler (tip, oran, siddet, aralik,
tohum) varyantin kendi manifest.csv'sinden. Kendi kendine kontrol: T3 icermeyen bir senaryo ayni parametrelerle bayt bayt ayni uretilmeli.

  python scripts/mk_t3fix_variants.py --e1 WORK/e1_v3 [--workers 24]
"""

import argparse
import csv
import filecmp
import os
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inject_offline import MANIFEST_FIELDS, inject_scenario     # noqa: E402

VARIANTS = ["v3_sev05", "v3_sev20", "v3_duty55", "v3_mixed"]
T3 = "object_pos_falsification"


def _duty(s):
    return tuple(float(x) for x in s.split(",")) if s else None


def _job(a):
    clean, out, r = a
    return inject_scenario(clean, out, r["attack_type"], float(r["attacker_ratio"]), int(r["inject_seed"]),
                           severity=float(r["severity"]), duty=_duty(r["duty"]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--e1", required=True, type=Path)
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args(argv)
    for v in VARIANTS:
        src, dst = a.e1 / v, a.e1 / f"{v}_t3fix"
        old = list(csv.DictReader(open(src / "manifest.csv")))
        hit = [r for r in old if T3 in r["attack_type"].split("+")]
        ctl = next(r for r in old if r["attack_type"] != "benign_only" and T3 not in r["attack_type"].split("+"))
        with tempfile.TemporaryDirectory(dir=a.e1) as tmp:
            tmp = Path(tmp)
            # kontrol: T3'suz senaryo ayni parametrelerle bayt bayt ayni mi
            _job((a.e1 / "clean" / f"{ctl['scenario_id']}.jsonl", tmp / "ctl", ctl))
            for suf in (".jsonl", ".ann.jsonl"):
                assert filecmp.cmp(tmp / "ctl" / f"{ctl['scenario_id']}{suf}", src / f"{ctl['scenario_id']}{suf}", shallow=False), \
                    (v, ctl["scenario_id"], suf)
            with Pool(a.workers) as pool:
                rows = pool.map(_job, [(a.e1 / "clean" / f"{r['scenario_id']}.jsonl", tmp / "new", r) for r in hit], chunksize=1)
            new = {r["scenario_id"]: r for r in rows}
            assert len(new) == len(hit)
            dst.mkdir()
            out = []
            for r in old:
                sid = r["scenario_id"]
                if sid in new:
                    n = new[sid]
                    assert n["attack_type"] == r["attack_type"] and n["attacker_ids"] == r["attacker_ids"] \
                        and str(n["inject_seed"]) == r["inject_seed"], sid
                    for suf in (".jsonl", ".ann.jsonl"):
                        os.replace(tmp / "new" / f"{sid}{suf}", dst / f"{sid}{suf}")
                    out.append(n)
                else:
                    for suf in (".jsonl", ".ann.jsonl"):
                        (dst / f"{sid}{suf}").symlink_to((src / f"{sid}{suf}").resolve())
                    out.append(r)
        with open(dst / "manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
            w.writeheader()
            w.writerows(out)
        print(f"{v}_t3fix: {len(hit)} senaryo yeniden enjekte, kontrol {ctl['scenario_id']} ayni, {len(out)} toplam", flush=True)


if __name__ == "__main__":
    main()
