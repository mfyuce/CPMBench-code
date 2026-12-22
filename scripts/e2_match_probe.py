import sys, glob, collections
sys.path.insert(0, sys.argv[1] + '/scripts')
from annotations import read_scenario
from matching import TimestepView, match_pairs, oracle_match_quality
# kullanim: e2_match_probe.py <repo> <n_senaryo> [veri_dizini]  (veri: .jsonl + varsa .ann.jsonl)
data = sys.argv[3] if len(sys.argv) > 3 else sys.argv[1] + '/dataset_v2'
files = [f for f in sorted(glob.glob(data + '/*.jsonl')) if not f.endswith('.ann.jsonl')][:int(sys.argv[2])]
acc = collections.defaultdict(lambda: [0, 0, 0])
for f in files:
    by = collections.defaultdict(list)
    for r in read_scenario(f):
        if r['timestep'] % 10 == 0 and r['label'] == 'benign':
            by[r['timestep']].append(r)
    for ts, recs in by.items():
        v = TimestepView(recs)
        for g in (1, 2, 4, 8):
            tp, fp, fn = oracle_match_quality(recs, v, match_pairs(v, g))
            a = acc[g]; a[0] += tp; a[1] += fp; a[2] += fn
for g, (tp, fp, fn) in sorted(acc.items()):
    print(f"kapi {g} m: precision {tp/max(tp+fp,1):.3f} recall {tp/max(tp+fn,1):.3f} (TP {tp}, FP {fp}, FN {fn})")
