"""Account-clustered macro comparison on identical queries and sampled/full panels."""
import numpy as np,json,csv
from pathlib import Path
from sparse_summary import metrics
root=Path('private/temporal_graph')
export=Path('temporal_graph/routing')
rows=[]
def compare(name,t,domains):
    folder=(root/'amazon3' if t==16801 else root)/'route'
    tag='catalog3' if t==16801 else 'catalog'
    db=[]
    for d in domains:
        with np.load(folder/f'{d}_{t}_{tag}.npz') as f:z=dict(f)
        if t==16071:z['excludeSelf']=np.load(folder/f'{d}_{t}_loo.npz')['excludeSelf']
        if t==16436:z.pop('excludeSelf',None)
        db.append(z)
    users=np.unique(np.concatenate([z['u'] for z in db]))
    ix=[np.searchsorted(users,z['u']) for z in db]
    names=[k for k in db[0] if k not in ('u','o') and (not k[-1].isdigit() or k.endswith('0') and k[-2].isalpha())]
    data=[]
    for d,z in zip(domains,db):
        y={k:metrics(z[k]) for k in names}
        for k in ['profile','gate']:
            y[k+'Wrong']=np.mean([metrics(z[k+str(j)]) for j in range(1,50)],0)
        data.append(y)
    names=list(data[0])
    result=dict(domains=domains,users=len(users),sizes=[len(z['u']) for z in db],overlap=[int(z['o'].sum()) for z in db])
    for i,protocol in enumerate(['sample','full']):
        r=result[protocol]={}
        def avg(k,aligned=False):
            return np.stack([q[k][i][:,z['o'] if aligned else slice(None)].mean(1) for q,z in zip(data,db)])
        for k in names:
            a=avg(k)
            r[k]=dict(overlap=avg(k,True).mean((0,1)).tolist(),avg=a.mean((0,1)).tolist(),domains=a.mean(1).tolist(),seed=a.mean(0).tolist())
            for d,per in zip(domains+['macro'],[*a,a.mean(0)]):
                for seed,m in zip([42,2026,2027],per):
                    rows.append([name,protocol,d,k,seed,*m])
        pairs=[('profile0','local'),('profile0','profileWrong'),('gate0','local'),('gate0','profile0'),('profileBag','bag'),('local','bag')]
        if t!=16436:pairs.append(('excludeSelf','local'))
        # Resample union user IDs, retaining all their domain queries per draw.
        effects=[np.stack([(q[a][i,:,:,0]-q[b][i,:,:,0]).mean(0) for a,b in pairs],1) for q in data]
        rng=np.random.default_rng(104)
        boot=[]
        for _ in range(20):
            draw=rng.integers(0,len(users),size=(100,len(users)))
            counts=np.bincount((draw+np.arange(100)[:,None]*len(users)).ravel(),minlength=100*len(users)).reshape(100,-1)
            boot.append(np.mean([counts[:,j]@v/counts[:,j].sum(1,keepdims=True) for j,v in zip(ix,effects)],0))
        interval=np.percentile(np.concatenate(boot),[2.5,97.5],axis=0)
        for j,(a,b) in enumerate(pairs):
            effect=(avg(a)-avg(b)).mean(0)
            r[a+'-'+b]=dict(delta=effect.mean(0).tolist(),seedMRR=effect[:,0].tolist(),paired95=interval[:,j].tolist())
        draws=np.mean([np.array([np.mean(100/z['profile'+str(j)][i]) for j in range(50)]) for z in db],0)
        r['swapsAtLeastReal']=int((draws[1:]>=draws[0]).sum())
        print(name,protocol,'local',np.round(r['local']['avg'],3),'profile',np.round(r['profile0']['avg'],3),'swaps',r['swapsAtLeastReal'])
        for k in ['profile0-local','profile0-profileWrong','gate0-local','excludeSelf-local']:
            if k in r:print(k,np.round([r[k]['delta'][0],*r[k]['seedMRR'],*r[k]['paired95']],4))
    return result
def previous():
    db={}
    for phase,count in [('valid',3),('test',9)]:
        for kind in ['scores','style']:
            for d in ['Book','Movie','Music']:
                with np.load(root/'route'/f'{d}_{phase}_{kind}{count}.npz') as z:
                    db[phase+'_'+kind+'_'+d]={k:metrics(z[k]).mean(1).tolist() for k in z.files if k not in ('u','o')}
    (export/'intermediate.json').write_text(json.dumps(db,indent=1))
def timing():
    parts=[np.load(root/'route'/(d+'_times.npz')) for d in ('Book','Movie','Music')]
    data={k:np.stack([metrics(z[k]).mean(2) for z in parts]) for k in parts[0].files if k!='u'}
    report={}
    for k,a in data.items():
        report[k]=dict(domains=a.mean(2).tolist(),seeds=a.mean(0).tolist(),avg=a.mean((0,2)).tolist())
        print(k,np.round(a.mean((0,2))[:,0],4))
    users=np.unique(np.concatenate([z['u'] for z in parts]))
    ix=[np.searchsorted(users,z['u']) for z in parts]
    keys=[('16436_local','16071_local'),('16436_local','16436_reverse'),('16436_source16436','16436_source16071'),('16071_source16436','16071_source16071')]
    delta=[np.stack([(100/z[x]-100/z[y]).mean(1).T for x,y in keys],1).reshape(len(z['u']),-1) for z in parts]
    rng=np.random.default_rng(104)
    boot=[]
    for _ in range(20):
        u=rng.integers(0,len(users),size=(100,len(users)))
        c=np.bincount((u+np.arange(100)[:,None]*len(users)).ravel(),minlength=100*len(users)).reshape(100,-1)
        boot.append(np.mean([c[:,i]@v/c[:,i].sum(1,keepdims=True) for i,v in zip(ix,delta)],0))
    ci=np.percentile(np.concatenate(boot),[2.5,97.5],axis=0).reshape(2,len(keys),2)
    for j,(a,b) in enumerate(keys):
        report[a+'-'+b]=dict(delta=(data[a]-data[b]).mean((0,2))[:,0].tolist(),sample95=ci[:,j,0].tolist(),full95=ci[:,j,1].tolist())
        print(a,b,np.round(ci[:,j,:].T,3))
    (export/'time.json').write_text(json.dumps(report,indent=1))
if __name__=='__main__':
    timing()
    previous()
    result={}
    for key,t in [('frozen',16071),('rolling',16436),('amazon3',16801)]:
        result[key]=compare(key,t,['Book','Movie','Music'] if t!=16801 else ['CDs_and_Vinyl','Books','Movies_and_TV'])
    (export/'comparison.json').write_text(json.dumps(result,indent=1))
    with (export/'metrics.csv').open('w',newline='') as f:
        csv.writer(f).writerows([['setting','protocol','domain','method','seed','MRR','HR10','NDCG10']]+rows)
