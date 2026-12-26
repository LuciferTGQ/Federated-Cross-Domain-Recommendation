"""How much can two-ranking policies achieve? Can peers recover the missed targets?
Fixed-budget expansion, offline only. No ranker receives an oracle label.
"""
import json,gc
import torch,numpy as np,scipy.sparse as sp
from collections import defaultdict
import rank_data as rd
from sparse_summary import metrics
from credit_model import write
from relation_backbone import gpu,round_cooling

home=rd.root/'retrieval'
def read(t,d,j,n,uid,kind):
    with np.load(rd.Path('private/credit/cache')/t/'42'/f'{d}{4 if j>=40 else 5}.npz') as f:order=list(f['names'])
    for name in order:
        with np.load(rd.root/'source'/t/d/str(j)/f'{kind}_{name}.npz') as f:
            assert np.array_equal(f['uid'],uid)
            W=sp.csr_matrix((f['values'],f['index'],f['offset']),shape=(len(uid),n))
            yield W,gpu(f['confidence']),gpu(f['pi'])
@torch.no_grad()
def evaluate(t,d,j):
    dest=home/t;dest.mkdir(exist_ok=True,parents=True)
    file=dest/f'{d}{j}.npz'
    if file.exists():return
    z=rd.data(t,d,j);q=z['y']>=0;u=z['row'][q];uid=z['uid'][u]
    y=gpu(z['y'][q]).long()
    H=rd.ed.matrix(z)[u]
    n=H.shape[1]
    mass=np.bincount(z['item'],weights=np.exp2((z['day']-z['cut'])/365.),minlength=n)
    # All candidates with no positive evidence fall back to this exact order.
    pop=gpu((-1-np.argsort(np.argsort(-mass,kind='stable'))).astype('f'))
    col=[];g=[];wrong=[];base=[]
    for s in rd.ed.seeds:
        with np.load(rd.root/'input'/t/f'{d}_{s}_{j}.npz') as f:
            assert np.array_equal(uid,f['uid'])
            col.append(gpu(f['col']).long());g.append(gpu(f['gate'].astype('f')))
            wrong.append(gpu(f['wgate'].astype('f')));base.append(f['base'])
    result={'local':np.stack(base),'uid':uid}
    result['active']=np.load(rd.root/'boundary'/t/'42'/f'{d}{j}_meta.npz')['active']
    items=torch.arange(n,device='cuda')
    for kind,gates in [('real',g),('wrong',wrong)]:
        sources=list(read(t,d,j,n,uid,kind));ranks=[];fill=[];baseline=[]
        for a in range(0,len(uid),64):
            sl=slice(a,a+64)
            truth=y[sl];seen=H[sl].tocoo();row=gpu(seen.row).long();ids=gpu(seen.col).long()
            scores=[torch.zeros((len(truth),n),device='cuda') for _ in gates]
            for k,(W,confidence,pi) in enumerate(sources):
                S=gpu(W[sl].toarray());bg=confidence[sl,None]*pi
                S-=torch.log1p(bg/(.001+bg))
                for i,V in enumerate(scores):V.addcmul_(S,gates[i][sl,k,None])
            per=[];live=[];fallback=[]
            for i,V in enumerate(scores):
                def rank(x):
                    x[row,ids]=-torch.inf
                    x.scatter_(1,col[i][sl],-torch.inf)
                    ref=x.gather(1,truth[:,None])
                    return (1+((x>ref)|((x==ref)&(items<truth[:,None]))).sum(1)).cpu().numpy()
                # All positions for a user are decided without the target.
                out=torch.where(V>0,V,pop[None,:])
                per.append(rank(out));live.append((out>0).sum(1).clamp_max(128).cpu().numpy())
                if kind=='real':fallback.append(rank(pop.expand_as(V).clone()))
            ranks.append(np.stack(per));fill.append(np.stack(live))
            if fallback:baseline.append(np.stack(fallback))
        result[kind]=np.concatenate(ranks,1);result[kind+'_used']=np.concatenate(fill,1)
        if baseline:result['pop']=np.concatenate(baseline,1)
        del sources
    np.savez(file,**result)
    print(t,j,d,len(u),flush=True)
def study(t,period,windows,tab):
    ids=[];rs=[];activity=[];intervals=defaultdict(list)
    for d in rd.ed.domains[t]:
        for j in windows:
            with np.load(home/t/f'{d}{j}.npz') as f:
                ids.append(f['uid']);activity.append(f['active'])
                loc=f['local']
                base=loc<=128
                add=[(f[k]<=128)&~base for k in ('pop','wrong','real')]
                rs.append(np.stack([base,(loc<=256)&~base,*add,f['real_used']/128],2))
                for arm,sub in [('long','boundary'),('wrong_long','boundary'),('guard','guard'),('soft','risk')]:
                    values=np.stack([np.load(rd.root/sub/t/str(s)/f'{d}{j}.npz')[arm] for s in rd.ed.seeds])
                    intervals[arm].append(metrics(values)-metrics(loc))
    activity=np.concatenate(activity)
    for label,q in [('all',activity>=0),('recent',activity>0),('inactive',activity==0)]:
        rec=np.concatenate(rs,axis=1)[:,q]
        uid,ix=np.unique(np.concatenate(ids)[q],return_inverse=True)
        scores=rec.mean(0)*100
        means=scores.mean(0)
        tab['recall'].append([t,period,label,len(ix),*means])
        value=scores[:,4,None]-scores[:,[1,2,3]]
        n=np.bincount(ix)
        Z=np.zeros((len(uid),3));np.add.at(Z,ix,value)
        idx=(Z!=0).any(1)
        length,bins=np.unique(n[~idx],return_counts=True)
        w=np.random.default_rng(71418).multinomial(len(uid),np.r_[np.ones(idx.sum()),bins]/len(uid),size=2000)
        boot=(w[:,:idx.sum()]@Z[idx])/(w@np.r_[n[idx],length])[:,None]
        lo,hi=np.percentile(boot,[2.5,97.5],axis=0)
        for i,k in enumerate(['local','pop','wrong']):
            tab['recall_pairs'].append([t,period,label,k,value[:,i].mean(),lo[i],hi[i]])
        for arm,rows in intervals.items():
            x=np.concatenate(rows,axis=1)[:,q]
            gain=x.clip(min=0).mean((0,1));loss=x.clip(max=0).mean((0,1))
            tab['limits'].append([t,period,label,arm,len(ix),int((x[:,:,1]>0).sum()),int((x[:,:,1]<0).sum()),*gain,*loss])
if __name__=='__main__':
    tab=defaultdict(list)
    for t in rd.ed.domains:
        for label,js in [('late',[6,7]),('early',[41,42,43])]:
            if label=='early' and t!='amazon':continue
            for d in rd.ed.domains[t]:
                for j in js:
                    round_cooling.cool();evaluate(t,d,j);gc.collect();torch.cuda.empty_cache()
            study(t,label,js,tab)
    write(home,'recall','data period group n hit128 local_added pop_added wrong_added real_added real_fill',tab['recall'])
    write(home,'recall_pairs','data period group reference delta low high',tab['recall_pairs'])
    write(home,'limits','data period group arm n enter3 exit3 potential_MRR potential_HR potential_NDCG adverse_MRR adverse_HR adverse_NDCG',tab['limits'])
