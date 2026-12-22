# ETSI TS 103 324 v2.1.1 md. 6.1.2.4, 2d ve Ek F (4 derece). Eski stage2 verisinin saldirgan olmayan istasyonlari; yalniz etki buyuklugu icin.
# K1 kuralina 2d (yer hizi yonu degisimi > 4 derece) eklenince dürüst istasyonlarin akisi ne kadar degisir
import sys, lzma, json, math, glob, random
from collections import defaultdict, Counter
from multiprocessing import Pool
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
from realism_layers import GenerationRules,_world_objs
class G(GenerationRules):
    def __init__(s,vmin): super().__init__("2020"); s.vmin=vmin; s.d={}
    def step(s,ts,tr):
        # 2d'yi saglayan nesnenin son kaydini silmek onu 'yeni' yapar -> dahil edilir
        for k,(X,Y,vx,vy) in tr.items():
            if k in s.last and k in s.d and math.hypot(vx,vy)>s.vmin and s.d[k][1]>s.vmin:
                a=abs((math.atan2(vy,vx)-s.d[k][0]+math.pi)%(2*math.pi)-math.pi)
                if a>math.radians(4): del s.last[k]
        inc=super().step(ts,tr)
        for k in inc or (): s.d[k]=(math.atan2(tr[k][3],tr[k][2]),math.hypot(*tr[k][2:]))
        return inc
def job(f):
    by=defaultdict(list); bad=set()
    for l in lzma.open(f,"rt"):
        r=json.loads(l)
        if r["label"]!="benign": bad.add(r["stationID"])
        by[r["stationID"]].append(r)
    c=Counter()
    for st,rs in by.items():
        if st in bad: continue
        gs={"base":GenerationRules("2020"),"kod":GenerationRules(),"d05":G(0.5),"d0":G(0.0)}
        rs.sort(key=lambda r:r["timestep"]); c["sec"]+=len(rs)*.1
        for r in rs:
            t=_world_objs(r); res={k:g.step(r["timestep"],t) for k,g in gs.items()}
            for k,i in res.items():
                if i is not None: c[k+"_m"]+=1; c[k+"_o"]+=len(i); c[k+"_le3"]+=len(i)<=3
            for k in("kod","d05","d0"): c[k+"_diff"]+=res[k]!=res["base"]
            c["ticks"]+=1
    return c
fs=sorted(glob.glob(sys.argv[1]+"/*.jsonl.xz")); random.Random(0).shuffle(fs)
with Pool(8) as p: T=sum(p.map(job,fs[:48]),Counter())
for k in("base","kod","d05","d0"): print(k,"CPM/s %.3f nesne/CPM %.3f <=3 %.4f nesne/s %.3f farkli_tik %.4f"%(T[k+"_m"]/T["sec"],T[k+"_o"]/T[k+"_m"],T[k+"_le3"]/T[k+"_m"],T[k+"_o"]/T["sec"],T[k+"_diff"]/T["ticks"]))
