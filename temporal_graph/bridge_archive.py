"""Frozen full-catalog policy on the earlier eight-epoch Amazon recommender.
Only query order, masks and historical score scale are inherited. No refit.
"""
from bridge_choice import *
from bridge_report import resolve
from credit_data import select_seed
from renew_eval import arrays
from sparse_summary import metrics
from credit_model import write
from credit_report import bootstrap
from collections import defaultdict

out=root/'archive'
@torch.no_grad()
def run(d,s,b,q,banks):
    path=out/f'{d}_{s}.npz'
    if path.exists():return
    src=select_seed(s)
    orig=arrays(2018,d,s)
    assert np.array_equal(q,orig.q) and np.array_equal(b.z['y'][q],orig.y)
    w=gpu(np.array(json.loads((src/(d+'.json')).read_text())['local']['params'],'f'))
    bias=gpu(orig.F)@w[:4];center=gpu(orig.mu)
    cfg=json.loads((resolve('choice','amazon',d,s)/'fit.json').read_text())
    prev=Path('private/trust/confirm')/f'amazon_{d}_{s}_5.npz'
    with np.load(prev) as f:records={k:f[k] for k in ('local','prefix','long','threshold')}
    items=torch.arange(b.n,device='cuda')
    scores=defaultdict(list)
    for i in range(0,len(q),128):
        sl=slice(i,i+128)
        raw=gpu(np.array(orig.L[sl]))
        a=bias+w[4]*gpu(np.array(orig.K[sl]))+w[5]*gpu(np.array(orig.D[sl]))
        invalid=~torch.isfinite(raw)
        a+=w[6]*(raw.masked_fill(invalid,0)-center)
        a[invalid]=-torch.inf
        y=gpu(orig.y[sl]).long()
        def rec(k,val):
            ref=val.gather(1,y[:,None])
            rank=1+((val>ref)|((val==ref)&(items<y[:,None]))).sum(1)
            scores[k].append(rank.cpu().numpy())
        rec('baseline',a)
        for key in ('real','wrong'):
            M=raw_vote(banks[key],sl)
            x=design(a,M,banks[key].x[sl])[0].cpu().numpy()
            for rule in (['personal','constant'] if key=='real' else ['personal']):
                g=gpu(infer(x,cfg[rule]).astype('f'))
                rec('wrong' if key=='wrong' else rule,a+(M*g[:,None,:]).sum(2))
    fresh={k:np.concatenate(v) for k,v in scores.items()}
    assert np.array_equal(fresh.pop('baseline'),records['local'])
    np.savez(path,**records,**fresh)
    print(d,s,metrics(fresh['personal']).mean(0).round(4),flush=True)
def main():
    out.mkdir(exist_ok=True,parents=True)
    ds=ed.domains['amazon'];tab=defaultdict(list);ids=[];acc=defaultdict(list)
    for d in ds:
        z=ed.load('amazon',d,5)
        b=NS(t='amazon',domain=d,j=5,n=int(z['n']),z=z)
        q=np.flatnonzero(z['y']>=0);rows=z['row'][q]
        ids.append(z['uid'][rows]);memo=[]
        if not all((out/f'{d}_{s}.npz').exists() for s in ed.seeds):
            banks={kind:make_bank(b,kind,rows) for kind in ['real','wrong']}
            for s in ed.seeds:run(d,s,b,q,banks)
            del banks
        for s in ed.seeds:
            with np.load(out/f'{d}_{s}.npz') as f:memo.append({k:metrics(f[k]) for k in f})
        for k in memo[0]:acc[k].append(np.stack([v[k] for v in memo]))
    avg={}
    for arm,values in acc.items():
        avg[arm]=[v.mean(0) for v in values]
        ds_avg=[v.mean(1) for v in values]
        for d,r in zip(ds+['macro','micro'],[*ds_avg,np.mean(ds_avg,0),np.concatenate(values,1).mean(1)]):
            for s,val in zip(ed.seeds+['mean'],[*r,r.mean(0)]):
                tab['scores'].append([d,s,arm,*val])
    point,boot=bootstrap(ids,avg,list(acc))
    for arm in ('personal','constant'):
        for ref in ['local','prefix','threshold','long','constant','wrong']:
            if arm==ref:continue
            delta=point[arm]-point[ref]
            lo,hi=np.percentile(boot[arm]-boot[ref],[2.5,97.5],axis=0)
            for k,name in enumerate(['MRR','HR10','NDCG10']):
                tab['pairs'].append([arm,ref,name,delta[k],lo[k],hi[k]])
    write(out,'archive_scores','domain seed arm MRR HR10 NDCG10',tab['scores'])
    write(out,'archive_pairs','arm reference metric delta low high',tab['pairs'])
if __name__=='__main__':main()
