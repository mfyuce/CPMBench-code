import sys,math,glob,numpy as np
sys.path.insert(0,sys.argv[1])
from annotations import iter_public,ann_path
from world_frame import ego_to_world_xy,ego_yaw
from pathlib import Path
from sklearn.metrics import roc_auc_score as A
from sklearn.ensemble import HistGradientBoostingClassifier as H
for d in sys.argv[2:]:
    X=[];Y=[];M=[];G=[]
    for gi,f in enumerate(sorted(x for x in Path(d).glob('*.jsonl') if '.ann.' not in x.name)):
        tr={}
        for r,a in zip(iter_public(f),iter_public(ann_path(f))):
            mal={m if not isinstance(m,dict) else m.get('objectID') for m in (a.get('maliciousObjects') or [])} if 'maliciousObjects' in a else None
            rp=r['managementContainer']['referencePosition'];vd=r['stationDataContainer']['vehicleData'];y=ego_yaw(vd['heading']);c,s=math.cos(y),math.sin(y)
            oa={o['objectID']:o for o in a.get('perceivedObjects',a.get('objects',[]))}
            for o in r['perceivedObjects']:
                if o['objectClassification']!='vehicle': continue
                x,z,u,w=o['xDistance'],o['yDistance'],o['xSpeed'],o['ySpeed'];P=ego_to_world_xy(rp['latitude'],rp['longitude'],vd['heading'],x,z)
                tr.setdefault((r['stationID'],o['objectID']),[]).append((r['timestep'],x,z,u,w,P[0],P[1],u*c-w*s,u*s+w*c,vd['speed'],vd['speed']*c,vd['speed']*s,bool(oa.get(o['objectID'],{}).get('isMalicious'))))
        for v in tr.values():
            v=np.array(v,float)
            for i in range(0,len(v)-10,10):
                w=v[i:i+11]
                if w[-1,0]-w[0,0]!=10: continue
                sd=.1+.02*np.hypot(w[:,1],w[:,2]).mean();dd=np.diff(w,axis=0)
                e=np.hypot(dd[:,1]-w[:-1,3]*.1,dd[:,2]-w[:-1,4]*.1)/sd
                g=np.hypot(dd[:,5]-w[:-1,7]*.1,dd[:,6]-w[:-1,8]*.1)/sd
                t=w[:,0]-w[0,0];rx=w[:,1]*1;gl=math.hypot(w[-1,5]-w[0,5]-w[:-1,7].mean(),w[-1,6]-w[0,6]-w[:-1,8].mean())/sd
                nx=np.diff(w[:,1],2)/sd;nz=np.diff(w[:,2],2)/sd
                X.append([e.mean(),g.mean(),gl,math.sqrt((nx**2+nz**2).mean()),np.ptp(np.hypot(w[:,7],w[:,8])),np.hypot(w[:,7],w[:,8]).mean(),np.hypot(w[:,1],w[:,2]).mean()]);Y.append(w[0,-1]);M.append(w[:,9].mean());G.append(gi)
    X,Y,M,G=map(np.array,(X,Y,M,G));print(d.split('/')[-2],len(Y),int(Y.sum()))
    for n,m in(('hepsi',M>-1),('gonderen>5',M>5),('duran',M<.5),('hareketli nesne',X[:,5]>1)):
        print(' ',n.ljust(16),{k:round(A(Y[m],X[m,j]),2) for j,k in enumerate(['ego_artik','dunya_artik','dunya_1s','2.fark','hiz_aralik','hiz','uzaklik'])})
    tr=G%3!=0
    for n,cols in(('gurultu/konum olculeri',[0,1,2,3]),('+ hiz aralik,hiz',[0,1,2,3,4,5])):
        h=H(random_state=0).fit(X[tr][:,cols],Y[tr]);print('  ogrenen',n,round(A(Y[~tr],h.predict_proba(X[~tr][:,cols])[:,1]),3))
