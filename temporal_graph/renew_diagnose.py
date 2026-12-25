"""Diagnostic only. Aggregate influence, top-ten exchange and user support, no refits.
Run at root of FedCDR-Compare, after cover_runs. All counts refer to the frozen catalog.
"""
from pathlib import Path
from collections import defaultdict
import csv,json
import numpy as np
import scipy.sparse as sp
from cover_risk import panel,apply,pool
from shift_drift import metrics,domains,source,seeds

save=Path('private/renew/diagnostic')
stats=Path('private/stability')
def table(name,rows):
    f=save/(name+'.csv')
    with f.open('w',newline='',encoding='utf-8') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:w.writerow({k:round(float(v),7) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
def get(tag,d,j):
    name=d+str(j)
    q=np.load(source/tag/name/'q.npz')
    H=sp.load_npz(stats/tag/'recent'/(name+'.npz'))
    n=H.shape[1]
    count=H.getnnz(axis=0)
    # Recent H weights each past distinct review as .25+.75*2^(-age in years).
    time=(H.sum(0).A1/count.clip(min=1)-.25)/.75
    year=(H>=.625).sum(0).A1
    x=q['x'];y=q['c'][:,0]
    V=np.load(pool/tag/name/'real.npz')
    eff=[];prior=[]
    for k in range(2):
        with np.load(source/'rich'/tag/name/(str(k)+'_real.npz')) as m:
            eff.append(np.expm1(2*(1+m['features'][:,2])))
            prior.append(m['pi'])
    orig=[];moved=[];exchanges=[];gate=[]
    # The verification gate was fitted on j=3 only. That window is in-sample.
    for s in seeds:
        v=panel(tag,d,s,j)
        cfg=json.loads((pool/tag/(d+str(s)+'_risks.json')).read_text())['long']
        z,g=apply(v,cfg)
        gate.append(g)
        new=np.lexsort((v.col,-(v.scores+z)),axis=1)
        old=np.lexsort((v.col,-v.scores),axis=1)
        case=np.arange(len(y))
        pos=v.label
        a=np.where(pos<0,129,1+(old==pos[:,None]).argmax(1))
        b=np.where(pos<0,129,1+(new==pos[:,None]).argmax(1))
        if j>3:
            with np.load(pool/tag/(d+str(s)+'_risks.npz')) as m:
                assert np.array_equal(m[str(j)+'/long'][1].clip(max=129),b)
                assert np.array_equal(m[str(j)+'/local'][1].clip(max=129),a)
        orig.append(a);moved.append(b)
        def entries(order):
            u=np.zeros_like(v.col,dtype=bool)
            np.put_along_axis(u,order[:,:10],True,axis=1)
            return u
        pa=entries(old);pb=entries(new)
        for kind,mask in [('in',pb&~pa),('out',pa&~pb)]:
            i,k=np.nonzero(mask)
            it=v.col[i,k];votes=v.orig[i,k];recent=v.short[i,k]
            # Reconstruct raw support by removing the negative term in the log ratio.
            cf=V['long'][i,:,0]+.5
            pi=np.stack([h[it] for h in prior],axis=1)
            center=np.log1p((cf*pi)/(.001+cf*pi))
            supported=(votes+center>1e-5).any(axis=1)
            pairs=(a[i]>10)&(b[i]<=10) if kind=='in' else (a[i]<=10)&(b[i]>10)
            exchanges.append(dict(kind=kind,idx=i,correct=(it==y[i]),peer_true_moves=pairs,
                logpop=np.log1p(count[it]),activity=time[it],ever_recent=(year[it]>0),
                year_share=year[it]/count[it].clip(min=1),old_order=(old[i]==k[:,None]).argmax(1)+1,
                new_order=(new[i]==k[:,None]).argmax(1)+1,delta=z[i,k],any_support=supported,
                positive_long=(votes>0).any(1),positive_recent=(recent>0).any(1),
                any_agree=((votes>0)&(recent>0)).any(1),
                cf=cf.max(1),margin=np.abs(v.scores[i,k]-v.scores[i,9:11].mean(1)),
                gate=g[i].sum(1),effect=np.stack(eff,1)[i].max(1),
                history=v.gap[i],length=(x[i]<n).sum(1),user_reliable=(V['long'][i,:,4]+.5).max(1)))
    a=np.stack(orig);b=np.stack(moved)
    delta=(metrics(b)-metrics(a)).mean(0)
    feat=dict(overlap=v.active.sum(1),history=v.gap,length=(x<n).sum(1),
        year_history=(H[q['ids']]>=.625).sum(1).A1,
        confidence=(V['long'][:,:,0]+.5).max(1),effective=np.stack(eff,1).max(1),
        aligned_mass=(V['long'][:,:,4]+.5).max(1),
        recent_agreement=V['long'][:,:,3].sum(1),overall_agreement=V['long'][:,:,2].sum(1),
        weight=np.mean(gate,0).sum(1),positive_year_share=year[y]/count[y].clip(min=1),
        positive_count=count[y],positive_activity=time[y])
    return dict(uid=v.uid,features=feat,delta=delta,old=a,new=b,exchanges=exchanges)
def fmt(m):return [float(x) for x in np.round(m,5)]
def vectors(q,z):
    a=q['old'][:,z];b=q['new'][:,z];delta=q['delta'][z]
    dm,dh,dn=delta.mean(0)
    return dict(n=len(delta),top128=int((a<=128).sum()),local_hits=int((a<=10).sum()),
        enter=int(((a>10)&(b<=10)).sum()),exit=int(((a<=10)&(b>10)).sum()),
        accounts_up=int((delta[:,1]>0).sum()),accounts_down=int((delta[:,1]<0).sum()),
        mrr=dm,hr=dh,ndcg=dn,
        mrr_without_best=(dm*len(delta)-delta[:,0].max())/max(1,len(delta)-1),
        mrr_without_worst=(dm*len(delta)-delta[:,0].min())/max(1,len(delta)-1),
        hr_without_best=(dh*len(delta)-delta[:,1].max())/max(1,len(delta)-1),
        ndcg_without_best=(dn*len(delta)-delta[:,2].max())/max(1,len(delta)-1))
def summary(tag,j,study,outputs):
    fed={};who=np.unique(np.concatenate([q['uid'] for q in study.values()]))
    d=np.zeros((len(who),3));cnt=0
    for name,q in study.items():
        uid=q['uid'];i=np.searchsorted(who,uid)
        total=q['delta'].sum(0);n=len(i)
        fed[name]=total/n
        d[i]+=(total/n-q['delta'])/(n-1)/len(study)
        cnt+=n
        key=dict(dataset=tag,period=j,domain=name)
        variables=q['features']
        overlap=variables['overlap']>0
        cases={'all':np.ones(n,bool),'none':~overlap,'source':overlap}
        for k,split in [('history',90),('length',10),('year_history',3),('confidence',.5),
                        ('aligned_mass',.5),('effective',10),('recent_agreement',0),('overall_agreement',0),
                        ('positive_year_share',.25),('positive_count',50)]:
            cases[f'{k}<={split}']=overlap&(variables[k]<=split)
            cases[f'{k}>{split}']=overlap&(variables[k]>split)
        for k,z in cases.items():
            if not z.any():continue
            outputs['strata'].append(dict(**key,group=k,**vectors(q,z)))
        outputs['exposure'].append(dict(**key,n=n,active=overlap.sum(),**{k:t[overlap].mean() for k,t in variables.items()}))
        for kind in ['in','out']:
            items=[t for t in q['exchanges'] if t['kind']==kind]
            data={k:np.concatenate([t[k] for t in items]) for k in items[0] if k!='kind'}
            for subset,keep in [('all',np.ones_like(data['correct'])),('correct',data['correct']),('peer',data['peer_true_moves'])]:
                if not keep.any():continue
                outputs['turnover'].append(dict(**key,kind=kind,subset=subset,slots=keep.sum(),
                    queries=len(np.unique(data['idx'][keep])),
                    **{k:t[keep].mean() for k,t in data.items() if k!='idx'}))
    macro=np.mean(list(fed.values()),0)
    allq=np.concatenate([q['delta'] for q in study.values()])
    lo=(macro+d).min(0);hi=(macro+d).max(0)
    print(tag,j,'macro',fmt(macro),'micro',fmt(allq.mean(0)),'minLOO',fmt(lo),'maxLOO',fmt(hi),flush=True)
    for metric,u,v,w,z in zip(['MRR','HR10','NDCG10'],macro,allq.mean(0),lo,hi):
        outputs['sensitivity'].append(dict(dataset=tag,period=j,metric=metric,domains=len(fed),accounts=len(who),queries=cnt,macro=u,micro=v,drop_any_one_min=w,drop_any_one_max=z))
def score_attribution(tag,d,j):
    # For H=128 and two sources, decompose the change in conditional log probability
    # symmetrically, and test removing each source while keeping all fitted coefficients.
    # No gate is trained here. Domain ids and user labels are not exported.
    from scipy.special import logsumexp,softmax
    q=source/tag/(d+str(j))
    names=list(np.load(q/'q.npz')['names']) if j<5 else list(np.load(q/'sources.npy'))
    scores=[]
    for s in seeds:
        cfg=json.loads((pool/tag/(d+str(s)+'_risks.json')).read_text())['long']
        v=panel(tag,d,s,j)
        r,g=apply(v,cfg)
        use=(v.label>=0)&v.active.any(1)
        y=v.label[use];ix=np.arange(len(y))
        old=v.scores[use].astype(float)
        r=r[use];w=v.orig[use]*g[use,None,:]
        def loggain(u):
            return u[ix,y]-logsumexp(old+u,axis=1)+logsumexp(old,axis=1)
        def getrank(u):
            items=v.col[use]
            score=old+u
            ref=score[ix,y][:,None]
            return 1+((score>ref)|((score==ref)&(items<items[ix,y][:,None]))).sum(1)
        base=getrank(0)
        one=r[ix,y]-(softmax(old,axis=1)*r).sum(1)
        gain=loggain(r)
        swap=panel(tag,d,s,j,True)
        assert np.array_equal(swap.uid,v.uid)
        alt=loggain(apply(swap,cfg)[0][use])
        by=[loggain(w[:,:,k]) for k in range(2)]
        for k,name in enumerate([*names,'both']):
            z=r if k==2 else w[:,:,k]
            b=getrank(z)
            vals=metrics(b)-metrics(base)
            allocation=gain if k==2 else .5*(by[k]+gain-by[1-k])
            scores.append(dict(dataset=tag,period=j,domain=d,origin=name,seed=s,
                queries=v.uid.size,n=len(y),first_order=float(one.mean()) if k==2 else '',
                loggain=float(loggain(z).mean()),credit=float(allocation.mean()),
                wrong_loggain=float(alt.mean()) if k==2 else '',mrr=vals[:,0].sum()/v.uid.size,
                hr=vals[:,1].sum()/v.uid.size,ndcg=vals[:,2].sum()/v.uid.size,
                enter=int(((b<=10)&(base>10)).sum()),exit=int(((b>10)&(base<=10)).sum())))
    return scores
def attribution():
    rows=[]
    for tag in ('expanded','douban'):
        for j in (3,4,5):
            for d in domains(tag):rows.extend(score_attribution(tag,d,j))
    table('source_ablation',rows)
def main():
    save.mkdir(exist_ok=True,parents=True)
    out=defaultdict(list)
    for tag in ('expanded','douban'):
        old={}
        for j in (4,5,3):
            data={d:get(tag,d,j) for d in domains(tag)}
            summary(tag,j,data,out)
            if j==4:old=data
            if j==5:
                for label,q in data.items():
                    u,l,r=np.intersect1d(old[label]['uid'],q['uid'],return_indices=True)
                    for window,t,ix in [(4,old[label],l),(5,q,r)]:
                        for group,m in [('shared',ix),('other',np.setdiff1d(np.arange(len(t['uid'])),ix))]:
                            if len(m):out['cohort'].append(dict(dataset=tag,period=window,domain=label,group=group,**vectors(t,m)))
    for name,rows in out.items():table(name,rows)
if __name__=='__main__':
    import sys
    save.mkdir(exist_ok=True,parents=True)
    if 'sources' not in sys.argv:main()
    attribution()
