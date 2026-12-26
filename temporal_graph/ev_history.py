"""Account/domain matched diagnostic for the previous frozen safe policy."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
root=Path('private/reliable/fp64')
def history():
    changes=defaultdict(lambda:defaultdict(list))
    for t,js in [('d16',[7,8]),('d17',[9,10,11])]:
        for j in js:
            for d in ['Book','Movie','Music']:
                if j>9 and d=='Movie':continue
                z=[]
                for s in [42,2026,2027]:
                    f=f'{t}/{s}/{d}{j}.npz'
                    with np.load(root/'pred'/f) as a,np.load(root/'extra'/f) as b:
                        z.append(100/b['safe']-100/a['local'])
                        recent=a['active'];uid=a['uid']
                for u,g,v in zip(uid,recent,np.mean(z,0)):
                    changes['recent' if g else 'inactive',t][d,int(u)].append(v)
    for g in ['inactive','recent']:
        a=changes[g,'d16'];b=changes[g,'d17']
        for key in ['all','Book','Movie','Music']:
            sel=lambda k:key=='all' or k[0]==key
            both=sorted(k for k in set(a)&set(b) if sel(k))
            for t,w in [('d16',a),('d17',b)]:
                obs=np.array([v for k,vs in w.items() if sel(k) for v in vs])
                m=np.array([np.mean(w[k]) for k in both])
                yield [g,key,t,len(obs),np.mean(obs),len(m),np.mean(m),
                       (obs>0).sum(),(obs<0).sum(),np.mean(np.clip(obs,-10,10)),
                       (obs.sum()-np.sum(obs[np.argsort(-abs(obs))[:5]]))/(len(obs)-5)]
if __name__=='__main__':
    out=Path('private/evidence/history.csv')
    with out.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('group domain fold queries delta matched_pairs matched_delta wins losses capped_10pp drop_largest_5'.split())
        for row in history():
            writer.writerow(row)
            print(*[round(v,4) if isinstance(v,float) else v for v in row])
