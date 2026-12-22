"""K7f ek denetimi (SONRADAN, sonuc goruldukten sonra): ATCLL saat dosyalarinda yinelenen nesneler bildirilen uretim esiklerini asiyor mu.
  python -I scripts/k7f_tetik.py ATCLL/cpm/cpm_*.jsonl.gz"""
import gzip,json,math,sys,collections as C
from multiprocessing import Pool
def j(f):
    c=C.Counter();last={}
    for l in gzip.open(f,'rt'):
        r=json.loads(l)['cpm'];t=r['managementContainer']['referenceTime']
        ids=set();trig=0;n=0
        for x in r['cpmContainers']:
            if x['containerId']!=5: continue
            for o in x['containerData']['perceivedObjects']:
                p=[o['position'][k]['value'] for k in('xCoordinate','yCoordinate')]
                v=o.get('velocity',{}).get('cartesianVelocity');v=[v[k]['value'] for k in('xVelocity','yVelocity')] if v else [0,0]
                s=math.hypot(*v);h=math.degrees(math.atan2(v[1],v[0]));a=o.get('angles',{}).get('zAngle',{}).get('value',0)
                i=o['objectId'];n+=1;q=last.get(i);last[i]=(t,p,s,h,a)
                if q is None or t-q[0]>=950: trig+=1;c['yeni/1s']+=1;continue
                if t==q[0]: continue
                d=math.dist(p,q[1]);w=lambda a,b:abs((a-b+180)%360-180)
                hit=d>4 or abs(s-q[2])>.5 or w(a,q[4])>=4 or (w(h,q[3])>=4 and s>0)
                c['yineleme<1s']+=1;c['esik asildi']+=hit;c['degismemis (konum<1cm, hiz ayni)']+=d<.01 and s==q[2]
                trig+=hit
        if n: c['dolu mesaj']+=1;c['en az bir tetik']+=trig>0;c['nesne']+=n;c['tetikli nesne']+=trig
    return c
if __name__=='__main__':
    with Pool(2) as p: t=sum(p.map(j,sys.argv[1:]),C.Counter())
    print(dict(t))
