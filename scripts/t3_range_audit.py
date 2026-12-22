"""T3 80 m kirpma izi: nesne mesafesi kuyrugu (benign / T3) ham kayitlardan. Kullanim: python t3_range_audit.py VERI_DIZINI"""
import glob, json, math, sys
import numpy as np
from multiprocessing import Pool
D = sys.argv[1]
def job(f):
    ann = [json.loads(l) for l in open(f[:-6] + ".ann.jsonl")]
    out = {"benign": [], "object_pos_falsification": []}
    for l, a in zip(open(f), ann):
        r = json.loads(l)
        lab = a.get("label", r.get("label"))
        if lab not in out: continue
        for o in r.get("perceivedObjects", []):
            out[lab].append(math.hypot(o["xDistance"], o["yDistance"]))
    return {k: np.array(v, dtype=np.float32) for k, v in out.items()}
fs = sorted(f for f in glob.glob(D + "/s*.jsonl") if not f.endswith(".ann.jsonl"))
with Pool(16) as p:
    parts = p.map(job, fs, chunksize=4)
for k in ("benign", "object_pos_falsification"):
    d = np.concatenate([x[k] for x in parts])
    print(k, f"n={len(d):,} max={d.max():.2f} p99.9={np.percentile(d,99.9):.2f} >80: {(d>80.005).mean():.2e} ({(d>80.005).sum()}) "
          f"in[79.99,80.01]: {((d>79.99)&(d<80.01)).mean():.2e} ({((d>79.99)&(d<80.01)).sum()}) >75: {(d>75).mean():.3f}")
