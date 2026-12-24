"""Calibrate transfer on hard candidates, conditional on top-100 retrieval. No candidate replacement."""
from relation_rolling import *
from scipy.optimize import minimize
from scipy.special import logsumexp
K=100
def full_prior(b,part,sl):
    if part=='test':return time_prior(b,part,sl)
    if b.tag=='expanded':
        return gpu(np.array(np.load(out/b.tag/(b.domain+'3')/'valid_full.npy',mmap_mode='r')[sl,0]))
    p=old/'flow'/(b.domain+'3')
    w=json.loads(Path('temporal_graph/flow/rhythm.json').read_text())[b.domain]['forward']
    return sum(torch.einsum('ijk,k->ij',gpu(np.array(np.load(p/(n+'.npy'),mmap_mode='r')[sl])).float(),gpu(a)) for n,a in [('readout',w[:5]),('time',w[5:])])
def correct(ops):
    for s,(inv,k,e,prior) in ops.items():
        # Estimate expected exposure under the *incoming peer weights*, not uniform users.
        mass=k.sum(0).A1
        pi=(e.T@mass)/mass.sum().clip(min=1e-8)
        ops[s]=(inv,k,e,gpu(pi))
    return ops
def feature(op,ids,x,top):
    z=signal(op,ids)
    past=F.pad(z,(0,1)).gather(1,x).clamp_min(0)
    trust=1-torch.exp(-past.sum(1)/((x<z.shape[1]).sum(1)+2).sqrt())
    return z.gather(1,top),trust
def build_top(m,b,part,a,center):
    test=part=='test';j=4 if test else 3
    xx,_,cc=b.s[part];ix=b.indices[part].cpu().numpy()
    groups=[correct(source_ops(b,j))];results=defaultdict(list)
    if test:groups.append(correct(source_ops(b,j,True)))
    for sl,y in predict_batches(m,b,part):
        t=full_prior(b,part,sl)
        base=t+a*(y-center)
        x,c=xx[sl],cc[sl]
        r,h=torch.where(x<b.n)
        base[r,x[r,h]]=-torch.inf
        score,it=base.topk(K,dim=1)
        def put(k,v):results[k].append(v.cpu().numpy())
        put('local',score);put('id',it);put('y',c[:,:1])
        # If the positive is outside the panel, membership and its rank do not change.
        put('rank',gpu(ranks(base,x,c).T))
        for ops,prefix in zip(groups,['','wrong']):
            f,g=zip(*[feature(op,ix[sl],x,it) for op in ops.values()])
            put(prefix+'delta',torch.stack(f,2))
            put(prefix+'gate',torch.stack(g,1))
    data={k:np.concatenate(v) for k,v in results.items()}
    data['uid']=b.gids[b.indices[part]].cpu().numpy()
    data['overlap']=np.logical_or.reduce([op[0][ix]>=0 for op in groups[0].values()])
    return data
def fitting(data,fold,adaptive):
    valid=(data['id']==data['y'])
    active=valid.any(1)&fold&data['overlap']
    y=valid[active].argmax(1)
    x=data['delta'][active].astype('d')
    base=data['local'][active].astype('d')
    if adaptive:x*=data['gate'][active,None,:]
    row=np.arange(len(x))
    def loss(w):
        z=base+x@w
        value=(logsumexp(z,1)-z[row,y]).sum()+2*(w@w)
        pp=softmax(z,axis=1);pp[row,y]-=1
        return value,np.einsum('ij,ijk->k',pp,x)+4*w
    return minimize(loss,np.zeros(x.shape[2]),jac=True,bounds=[(0,2)]*x.shape[2],method='L-BFGS-B').x
def rerank(data,w,adaptive,wrong=False):
    # Reorder within the retrieved set. Exact full ranks including the unchanged tail.
    prefix='wrong' if wrong else ''
    z=data['delta' if not wrong else 'wrongdelta']
    if adaptive:z=z*data[prefix+'gate'][:,None,:]
    score=data['local']+z@w
    item=data['id'];positive=data['y']
    ix=np.flatnonzero((item==positive).any(1))
    best=score[ix,(item[ix]==positive[ix]).argmax(1)][:,None]
    ans=data['rank'][:,1].copy()
    ans[ix]=1+((score[ix]>best)|((score[ix]==best)&(item[ix]<positive[ix]))).sum(1)
    return ans
@torch.no_grad()
def top(bs,big,mode,seed):
    tag=bs[0].tag;stamp=pub/f'{tag}_{mode}_{seed}_top.json'
    # A published JSON alone cannot stand in for the per-query ranks needed downstream.
    if (out/tag/f'{mode}_{seed}'/'top_test.npz').exists() and stamp.exists():return
    path,ms,_=load(bs,big,mode,seed)
    coeff=json.loads((pub/f'{tag}_{mode}_{seed}_rolling.json').read_text())['coeff']
    centers=[train_center(m,b) for b,m in zip(bs,ms)]
    record=dict(mode=mode,dataset=tag,seed=seed,validation={},test={},parameters={})
    if big and mode=='recent_silent':
        # Separate TF32 rounding from the two mathematical score implementations.
        allow=torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32=False
        record['fp32_score_check']=[check_scoring(m,b) for m,b in zip(ms,bs)]
        torch.backends.cuda.matmul.allow_tf32=allow
    for part in ['valid','test']:
        db={};start=time.time()
        for m,b,ctr in zip(ms,bs,centers):
            d=b.domain;key='validation' if part=='valid' else 'test'
            data=build_top(m,b,part,coeff[d]['local'],ctr)
            r=data['rank'][:,1]
            perf={'local':r}
            if part=='valid':
                record['parameters'][d]=dict(topHits=int(((r<=K)&data['overlap']).sum()),sources=list(json.loads((out/tag/(d+'3')/'edges.json').read_text())))
                for adaptive,method in [(False,'flat'),(True,'adaptive')]:
                    w=fitting(data,np.ones(len(r),bool),adaptive)
                    record['parameters'][d][method]=w.tolist()
                    perf[method]=r.copy()
                    for f in range(5):
                        test=data['uid']%5==f
                        ww=fitting(data,~test,adaptive)
                        perf[method][test]=rerank(data,ww,adaptive)[test]
            else:
                for adaptive,method in [(False,'flat'),(True,'adaptive')]:
                    w=record['parameters'][d][method]
                    for wrong in [False,True]:
                        perf[method+('_wrong' if wrong else '')]=rerank(data,w,adaptive,wrong)
            for k,y in perf.items():
                record[key].setdefault(k,{})[d]=metrics(y).mean(0).tolist()
                db[d+'/'+k]=y
            for k in ['uid','overlap']:db[d+'/'+k]=data[k]
        np.savez(path/('top_'+part+'.npz'),**db)
        print(tag,mode,seed,part,{k:round(float(np.mean(list(z.values()),0)[0]),5) for k,z in record[key].items()},int(time.time()-start),flush=True)
    stamp.write_text(json.dumps(record,indent=1))
if __name__=='__main__':
    big=sys.argv[1]=='expanded';bs,_=ready(big)
    for b in bs:b.h.append(rolling_history(b.domain,b.gids.cpu().numpy(),big))
    for seed in map(int,sys.argv[2].split(',')):
        for mode in sys.argv[3:]:top(bs,big,mode,seed);gc.collect()
