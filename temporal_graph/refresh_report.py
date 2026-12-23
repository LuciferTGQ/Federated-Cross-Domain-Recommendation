"""Three-seed summaries, aligned account bootstrap and influence diagnostics."""
from refresh_equal import *
import csv
lines=[]
def table(d,part):
    p=work/f'{d}_{part}'
    if part=='equal':
        z=dict(np.load(str(p)+'.npz'))
        z.update(dict(np.load(work/f'{d}_refit.npz')))
        result={k:metrics(v) for k,v in z.items() if k!='u'}
        result['fixedIncrement']=result['fixed']-result['old']
        result['symIncrement']=result['fixedUndirected']-result['oldUndirected']
        for m in ['shuffle','mix']:
            result[m]=np.mean([result[m+str(seed)] for seed in seeds],0)
        return z['u'],result
    z=dict(np.load(str(p)+'_transfer.npz'))
    y=dict(np.load(str(p)+'_agree.npz'))
    assert np.array_equal(z['catalog'],y['plain'])
    result={k:metrics(v) for k,v in {**z,**y}.items() if k not in ['u','changed','approved','plain']}
    if part=='test':
        for m in ['screen','half','plain','agree']:
            result[m+'Wrong']=np.mean([result[m+'Swap'+str(j)] for j in range(5)],0)
    return z['u'],result
def summarize(part):
    data=[table(d,part) for d in dom]
    allusers=np.unique(np.concatenate([u for u,_ in data]))
    ix=[np.searchsorted(allusers,u) for u,_ in data]
    result=dict(domains=dom,queries=[len(i) for i in ix],unique=len(allusers))
    pairs=[('fixed','old'),('roll','fixed'),('roll','old'),('fixed','mix'),('roll','rollSym'),('old','oldSym'),('fixed','fixedSym'),('roll','shuffle'),('roll','rollOldPop'),('rollOldPop','old')]
    pairs.extend([('old','oldUndirected'),('fixed','fixedUndirected'),('roll','rollUndirected'),('fixedIncrement','symIncrement'),('fixedUndirected','oldUndirected')])
    if part!='equal':
        pairs=[(k,'local') for k in ['previous','catalog','hold','short','agree','only0','only1']]
        if part=='test':pairs.extend([('half','local'),('screen','local'),('catalog','plainWrong'),('agree','agreeWrong'),('screen','screenWrong'),('agree','catalog')])
    for i,protocol in enumerate(['sample','full']):
        record=result[protocol]={}
        for k in data[0][1]:
            if 'Swap' in k:continue
            values=np.stack([v[k][i].mean(1) for _,v in data])
            record[k]=dict(domains=values.mean(1).tolist(),seeds=values.mean(0).tolist(),avg=values.mean((0,1)).tolist())
            for d,arr in zip(dom+['macro'],[*values,values.mean(0)]):
                for seed,q in zip(seeds,arr):
                    lines.append([corp,part,protocol,d,k,seed,*q])
        # Each row is one distinct account. Contributions are combined across all domains of that account.
        effects=[np.stack([(m[a][i,:,:,0]-m[b][i,:,:,0]).mean(0) for a,b in pairs],1) for _,m in data]
        if part=='valid':continue
        contributions=np.zeros((len(allusers),len(pairs)))
        for j,v in zip(ix,effects):contributions[j]+=v/(len(j)*len(dom))
        rng=np.random.default_rng(3001)
        boot=[]
        for _ in range(20):
            a=rng.integers(0,len(allusers),(100,len(allusers)))
            count=np.bincount((a+np.arange(100)[:,None]*len(allusers)).ravel(),minlength=100*len(allusers)).reshape(100,-1)
            boot.append(np.mean([count[:,j]@v/count[:,j].sum(1,keepdims=True) for j,v in zip(ix,effects)],0))
        ci=np.percentile(np.concatenate(boot),[2.5,97.5],axis=0)
        for k,(a,b) in enumerate(pairs):
            effect=(np.array(record[a]['seeds'])-record[b]['seeds'])
            record[a+'-'+b]=dict(delta=effect.mean(0).tolist(),seed=effect[:,0].tolist(),ci=ci[:,k].tolist(),
                topAccount=contributions[:,k].max(),negativeAccount=contributions[:,k].min(),
                domainPeak=[v[:,k].max()/len(v) for v in effects])
        print(corp,part,protocol,{k:round(v['avg'][0],4) for k,v in record.items() if 'avg' in v and k in ['old','fixed','roll','local','profile','previous','catalog','short','screen','half','hold','agree','agreeWrong']},flush=True)
    return result
def audit(d):
    x=read(d,'train')
    counts=dict(items=int((root/d/'num_items.txt').read_text()),trainUsers=len(x),trainEvents=sum(len(q)-1 for q in x))
    if corp=='douban':counts.update(json.loads((work/f'{d}_counts.json').read_text()))
    a=np.load(work/f'{d}_test_agree.npz')
    counts.update(changed=int(a['changed'].sum()),approved=int(a['approved'].sum()))
    return counts
if __name__=='__main__':
    a={k:summarize(k) for k in (['equal'] if corp=='douban' else [])+['valid','test']}
    a['counts']={d:audit(d) for d in dom}
    (dest/f'{corp}_results.json').write_text(json.dumps(a,indent=1))
    with (dest/f'{corp}_metrics.csv').open('w',newline='') as f:
        csv.writer(f).writerows([['corpus','part','candidates','domain','method','seed','MRR','HR10','NDCG10']]+lines)
