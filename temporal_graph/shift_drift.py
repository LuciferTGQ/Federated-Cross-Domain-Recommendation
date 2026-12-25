"""Observed change = selection into matches + within matches + change out of matches."""
from sparse_summary import metrics,seeds
import numpy as np,json,sys
from pathlib import Path
meta=Path('temporal_graph/stability')
source=Path('private/personal')
def domains(tag):return list(json.loads(Path('temporal_graph/personal',tag+'_later.json').read_text()))
def dates(tag,d,j):
    if j==5:
        z=np.load(source/tag/(d+'5')/'hist.npz')
        return z['date'][z['q']],None
    f=Path('private','douban-seq' if tag=='douban' else 'amazon-expanded',d,('test' if j==4 else 'valid')+'_days.json')
    ts=json.loads(f.read_text())
    x=np.zeros_like(np.load(source/tag/(d+str(j))/'q.npz')['x'])
    for k,row in enumerate(ts):x[k,:len(row)-1]=row[:-1]
    return x,np.array([r[-1] for r in ts])
def cut(tag,j):return ([0,0,0,16071,16436,16801] if tag=='douban' else [0,0,0,16801,17167,17532])[j]
def study(tag):
    data={};allm={}
    for d in domains(tag):
        z=[np.load(source/tag/str(s)/f'anch{j}.npz') for j in [4,5] for s in seeds]
        ids=[a[d+'/id'] for a in z[::3]]
        u,left,right=np.intersect1d(*ids,return_indices=True)[0:3]
        clean=dates(tag,d,4)[1]<cut(tag,5)
        assert clean[left].all()
        table=data[d]=dict(earlier=len(ids[0]),past=int(clean.sum()),later=len(ids[1]),matched=len(u))
        for name,k in [('local','base'),('gain','joint'),('vote','joint_votes'),('fixed','scalar'),('swapped','joint_swap')]:
            v=[metrics(a[d+'/'+k][1])-(0 if k=='base' else metrics(a[d+'/base'][1])) for a in z]
            first,late=np.mean(v[:3],0),np.mean(v[3:],0)
            m1,m2=first[left],late[right]
            a,b,c,e=[r.mean(0) for r in (first,m1,m2,late)]
            tab=dict(earlier=a,prior_year=first[clean].mean(0),common_before=b,common_after=c,later=e,
                    change=e-a,within=c-b,composition=(e-c)+(b-a),entry=e-c,selection=b-a,
                    new_only=late[~np.isin(ids[1],u)].mean(0))
            table[name]={k:v.tolist() for k,v in tab.items()}
        for m,l in [(4,left),(5,right)]:
            path=source.parent/'stability'/tag/'42'/f'{d}{m}.npy'
            if not path.exists():continue
            n=np.load(path,mmap_mode='r').shape[1]
            q=np.load(source/tag/(d+str(m))/'q.npz')
            ts=dates(tag,d,m)[0];mask=q['x']<n
            recent=((ts>=cut(tag,m)-365)&mask).sum(1)
            age=cut(tag,m)-ts[np.arange(len(ts)),mask.sum(1)-1]
            assert age.min()>0
            table['activity'+str(m)]={'prior_year':float(recent.mean()),'matched_year':float(recent[l].mean()),
                 'median_gap':float(np.median(age)),'common_gap':float(np.median(age[l]))}
        for a in z:a.close()
    for mode in ['local','gain','vote','fixed','swapped']:
        allm[mode]={k:np.mean([r[mode][k] for r in data.values()],0).tolist() for k in data[d][mode]}
        if mode in ['local','gain']:
            print(tag,mode,'earlier later change within composition')
            print(np.round([allm[mode][k] for k in ['earlier','later','change','within','composition']],5))
    for d,r in data.items():print(d,'same gain',np.round([r['gain'][k] for k in ['common_before','common_after']],4).tolist(),r['matched'])
    (meta/(tag+'_drift.json')).write_text(json.dumps(dict(domains=data,macro=allm),indent=1))
if __name__=='__main__':
    for arg in sys.argv[1:]:study(arg)
