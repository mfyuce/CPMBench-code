# R1 graf denetimi (c) ek kontrol: ayni gercek nesneyi goren iki BENIGN istasyonun dunya cercevesi konum farki (dp) ve kapi gecis orani.
# cd scripts && python graf_cift_fark.py   (veri yolu asagida; clean ya da v3_t3fix)
import sys, random, numpy as np
sys.path.insert(0, '.')
from pathlib import Path
from collections import defaultdict
from annotations import read_scenario, scenario_files
from matching import TimestepView, _cost
fs = scenario_files(Path.home()/'cpmbench_r1/e1_v3/clean'); random.Random(1).shuffle(fs)
dp, dv, mal = [], [], []
for f in fs[:25]:
    by = defaultdict(list)
    for r in read_scenario(f): by[r['timestep']].append(r)
    for ts in range(0, 900, 10):
        rs = by.get(ts, []); v = TimestepView(rs)
        gt = {r['stationID']: [(o.get('groundTruthID'), r['label'] != 'benign') for o in r['perceivedObjects']] for r in rs}
        sts = v.stations
        for i, A in enumerate(sts):
            for B in sts[i+1:]:
                for a_, (ga, ma) in enumerate(gt[A]):
                    for b_, (gb, mb) in enumerate(gt[B]):
                        if ga is not None and ga == gb:
                            C, D = _cost(v.objs[A][a_:a_+1], v.objs[B][b_:b_+1])
                            dp.append(D[0,0]); dv.append((C[0,0]-D[0,0])/0.5); mal.append(ma or mb)
dp, dv, mal = map(np.array, (dp, dv, mal))
b = ~mal
print('benign ciftler', b.sum(), 'dp yuzdelik 50/75/90', np.percentile(dp[b],[50,75,90]).round(2), 'dv', np.percentile(dv[b],[50,75,90]).round(2))
print('dp+0.5dv<=4 orani (benign)', ((dp+0.5*dv)[b]<=4).mean().round(3), ' dp<=4', (dp[b]<=4).mean().round(3))
