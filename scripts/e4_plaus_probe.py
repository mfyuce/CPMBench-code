import sys, glob, collections
sys.path.insert(0, sys.argv[1] + '/scripts')
import numpy as np, pandas as pd
from annotations import read_scenario
from plausibility import plausibility_for_records, PLAUS_COLS
rows = []
for f in sorted(glob.glob(sys.argv[1] + '/dataset_v2/*.jsonl'))[:int(sys.argv[2])]:
    recs = read_scenario(f)
    pl = plausibility_for_records(recs)
    for r in recs:
        if r['timestep'] % 5 == 0:
            rows.append([r['label']] + pl[(r['timestep'], r['stationID'])])
d = pd.DataFrame(rows, columns=['label'] + PLAUS_COLS)
pd.set_option('display.width', 200)
print(d.groupby('label')[PLAUS_COLS].median().round(3))
print(d.groupby('label')[PLAUS_COLS].mean().round(3))
