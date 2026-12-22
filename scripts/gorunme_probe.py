"""
T1/T6 "ilk_gorunme" izinin ayristirmasi (wide_probe, AUC 0,98 / 0,95): pay uzakliktan mi (yakinda belirme), sabit baslangic anindan mi (5 s)?
Yalniz okur. Nesne izi pencereleri wide_probe.scenario ile ayni; egitim/sinama ayrimi da. "sonradan": her iki sinifta da yalniz 5 s'den once
GORUNMEYEN izler (sabit baslangic aninin ve senaryo basinda zaten gorunen nesnelerin etkisi cikar).

  python scripts/gorunme_probe.py --data D/v3_r1 --workers 16 --out gorunme_v3.csv
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd                                            # noqa: E402
from annotations import scenario_files                         # noqa: E402
from inject_offline import WARMUP_TICKS                        # noqa: E402
from wide_probe import OBJ, STA, probe, scenario               # noqa: E402

G = {"yalniz uzaklik": ["o_first_d"], "yalniz baslangic ani": ["o_first_t"], "yalniz yas": ["o_age"], "yalniz eksik tik": ["o_miss"],
     "uzaklik+yas": ["o_first_d", "o_age"], "uzaklik+an": ["o_first_d", "o_first_t"], "hepsi": OBJ["ilk_gorunme"]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    O, S = [], []
    with Pool(a.workers) as pool:
        for o, s in pool.imap_unordered(scenario, scenario_files(a.data)):
            O += o
            S += s
    base = ["kind", "sc", "y"]
    d = pd.DataFrame(O, columns=base + [c for g in OBJ.values() for c in g])
    s = pd.DataFrame(S, columns=base + [c for g in STA.values() for c in g])
    d["y"], s["y"] = d["y"].astype(int), s["y"].astype(int)
    d["o_first_t"] = d["o_first_t"].round().astype(int)
    rows = []
    for k in ("ghost_vehicle", "coordinated_fdi"):
        x = d[d["kind"] == k].reset_index(drop=True)
        for ad, v in (("tum izler", x), ("sonradan", x[x["o_first_t"] >= WARMUP_TICKS].reset_index(drop=True))):
            rows += [(k, ad, len(v), int(v["y"].sum()), *r) for r in probe(v, G)]
        iz = x.groupby(["sc", "o_id", "y", "o_first_t", "o_first_d"]).size().reset_index()      # iz basina bir satir
        for y, ad in ((1, "sahte"), (0, "durust")):
            t = iz[iz["y"] == y]
            late = t[t["o_first_t"] >= WARMUP_TICKS]
            q = late["o_first_d"].quantile([.1, .25, .5, .75, .9]).round(1).tolist()
            print(f"{k} {ad}: {len(t)} iz; basinda gorunen {(t['o_first_t'] == 0).mean():.3f}; tam {WARMUP_TICKS}. tikte baslayan "
                  f"{(t['o_first_t'] == WARMUP_TICKS).mean():.3f}; sonradan baslayan {len(late)}, bunlardan ilk uzakligi 10-60 m "
                  f"{late['o_first_d'].between(10, 60).mean():.3f}; uzaklik %10/25/50/75/90 {q}")
    r = pd.DataFrame(rows, columns=["attack", "izler", "n", "n_pos", "olcu", "auc", "en_iyi_tek", "tek_auc"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    r.to_csv(a.out, index=False)
    print(r.round(3).to_string(index=False))
    print("istasyon pencerelerinde saldiri payi p ve hep-saldiri diyen kuralin F1'i, 2p/(1+p):")
    for k, v in s.groupby("kind"):
        q = v["y"].mean()
        print(f"  {k}: p {q:.3f}, F1 {2 * q / (1 + q):.3f}")


if __name__ == "__main__":
    main()
