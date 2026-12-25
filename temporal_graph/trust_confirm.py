"""Prespecified prefix diagnostics, rate-matched controls, and replay on the old catalog."""
import numpy as np
from types import SimpleNamespace
from trust_alignment import switch, learn, infer
from trust_cache import root, read, cd, write, json
from trust_fit import metrics
from credit_report import bootstrap
from collections import defaultdict
from scipy.stats import rankdata

def load(t,d,s,j):
    if t=='expanded':
        h=cd.pool/t
        gate=json.loads((h/f'{d}{s}_risks.json').read_text())['long']
        prior=cd.dates(t,d,j)[1]<cd.cut(t,j+1) if j<5 else None
        out=[]
        for swap in [False,True]:
            v=cd.panel(t,d,s,j,swap)
            g=cd.apply(v,gate)[1]
            i=np.lexsort((v.col,-v.scores),axis=1);r=np.arange(len(i))[:,None]
            msg=v.orig[r,i]*g[:,None,:]
            y=np.where(v.label>=0,(i==v.label[:,None]).argmax(1),-1)
            out.append(SimpleNamespace(z=v.scores[r,i].astype(float),col=v.col[r,i],A=msg,feature=v.x,
                       y=y,base=v.local[1] if j>3 else None,uid=v.uid,prior=prior,gate=g,all_n=len(y)))
        return out
    p=read(t,d,s,j)
    with np.load(root/'wrong'/f'{t}_{d}_{s}_{j}.npz') as f:
        return p,SimpleNamespace(**{**vars(p),**dict(f)})
def profile(t,p,kind):
    # In the earlier Douban and frozen Amazon pipeline, recency is column 6 (not 5).
    cols={'prefix':[2,3,4,5],'common':[2,3,4,5 if t=='amazon' else 6],
          'support':[2,3,4],'activity':[2,3]}[kind]
    return p.feature[:,:,cols]
def fit(hist,t,kind,fold=None):
    par=[]
    for k in [0,1]:
        pairs=[]
        for p,w in hist:
            ok=p.prior&(p.gate[:,k]>0)&(w.gate[:,k]>0)
            if fold is not None:ok &= p.uid%5!=fold
            pairs.append([profile(t,z,kind)[ok,k] for z in (p,w)])
        par.append(learn(*[np.vstack(a) for a in zip(*pairs)]))
    return par
def logits(t,p,kind,par):
    X=profile(t,p,kind)
    return np.column_stack([infer(X[:,k],c) for k,c in enumerate(par)])
def threshold(w):
    use=w.prior&(w.gate.sum(1)>0)
    m=w.A[use,:10].sum(2)
    return np.quantile((m-m[:,0,None]).max(1),.90)
def duel(p):
    p.m=p.A.sum(2)
    head=np.lexsort((p.col,-p.z-p.m),axis=1)[:,:10]
    r=np.flatnonzero((head[:,0]!=0)&(head==0).any(1))
    champ=head[r,0]
    diff=p.A[r,champ]-p.A[r,0]
    mass=diff.clip(min=0)
    return r,mass/mass.sum(1,keepdims=True).clip(min=1.e-12),diff.sum(1),p.z[r,0]-p.z[r,champ]
def decision(L,r,W,signal,q):
    return signal*np.exp((W*L[r]).sum(1).clip(0,20))>q
def replace(default,other,r,g):
    result=default.copy();result[r[g]]=other[r[g]]
    return result
def controls(p,r,v,gap,obs,plain):
    # Preserve every decision above the original noise floor, matching only new releases below.
    weak=np.flatnonzero(~plain)
    n=int(obs[weak].sum())
    out={}
    for k,val in [('vote',v),('margin',v-gap),('scale',-gap/v.clip(min=1.e-12))]:
        z=plain.copy()
        z[weak[np.argsort(-val[weak],kind='stable')[:n]]]=True
        out['equal_'+k]=z
    strata=(p.gate[r,0]>0).astype(int)+2*(p.gate[r,1]>0)
    for name,x in [('source',None),('signal',v),('stratum',gap)]:
        if x is not None:strata=strata*4+np.searchsorted(np.quantile(x,[.25,.50,.75]),x)
        z=plain.astype(float)
        groups=strata[weak]
        rate=np.bincount(groups,weights=obs[weak],minlength=1)/np.bincount(groups,minlength=1).clip(min=1)
        z[weak]=rate[groups];out['equal_'+name]=z
    return out
def evaluate(t,d,s,j,hist,p,w,records):
    q=threshold(hist[-1][1])
    r,W,v,gap=duel(p)
    plain=v>q
    out={'threshold':plain,'raw_support':plain|((W*p.feature[r,:,4]).sum(1)>0)}
    folder=root/'confirm';name=f'{t}_{d}_{s}_{j}'
    models={};prob={}
    for kind in ['prefix','common','activity','support']:
        cfg=fit(hist,t,kind)
        models[kind]=cfg
        L=logits(t,p,kind,cfg);L0=logits(t,w,kind,cfg)
        prob[kind]=L
        out[kind]=decision(L,r,W,v,q)
        for k in range(2):
            ok=(p.gate[:,k]>0)&(w.gate[:,k]>0);n=ok.sum()
            auc=(rankdata(np.r_[L[ok,k],L0[ok,k]])[:n].sum()-n*(n+1)/2)/n**2
            records['quality'].append([t,j,d,s,kind,k,n,auc])
    # Same prefix model without seeing any historical query of the evaluated account.
    hold=np.zeros_like(L)
    for f in range(5):
        ii=p.uid%5==f
        hold[ii]=logits(t,p,'prefix',fit(hist,t,'prefix',f))[ii]
    out['crossfit']=decision(hold,r,W,v,q)
    out.update(controls(p,r,v,gap,out['prefix'],plain))
    full,lock=switch(p)
    if t=='expanded':
        with np.load(cd.pool/t/f'{d}{s}_slots.npz') as a:assert np.array_equal(a[str(j)+'/long'][1],full)
    else:
        with np.load(root/'align'/(name+'.npz')) as a:
            assert np.array_equal(replace(lock,full,r,out['prefix']),a['prefix_full'])
    rr={k:replace(lock,full,r,g) for k,g in out.items() if g.dtype==bool}
    rr.update(local=p.base,long=full,lock=lock)
    ri,weights,signal,_=duel(w)
    full0,lock0=switch(w)
    rr['wrong']=replace(lock0,full0,ri,decision(logits(t,w,'prefix',models['prefix']),ri,weights,signal,q))
    rr['wrong_long']=full0
    (folder/(name+'.json')).write_text(json.dumps(dict(q=q,models=models)))
    np.savez(folder/(name+'.npz'),**rr)
    m={a:metrics(x) for a,x in rr.items()}
    previous=np.isin(p.uid,hist[-1][0].uid[hist[-1][0].prior])
    for arm in ['long','threshold','prefix','common','wrong']:
        for label,flag in [('returning',previous),('other',~previous)]:
            f=m[arm]-m['local']
            if flag.any():records['cohort'].append([t,j,d,s,arm,label,int(flag.sum()),*f[flag].mean(0)])
    for k,g in out.items():
        if g.dtype!=bool:
            y=m['lock'].copy()
            y[r]+=g[:,None]*(m['long'][r]-y[r])
            m[k]=y
        effect=m['long'][r,0]-m['lock'][r,0]
        records['actions'].append([t,j,d,s,k,len(p.y),len(r),g.sum(),(effect>0).sum(),(effect<0).sum(),
                                    g[effect>0].sum(),g[effect<0].sum()])
    return m
def summarize(t,j,ids,store,total,records):
    ds=cd.clients.get(t) or cd.domains(t)
    avg={};means={}
    for a,parts in store.items():
        avg[a]=[x.mean(0) for x in parts]
        by=[v.mean(1) for v in parts]
        means[a]=np.mean(by,axis=0)
        for d,x in zip(ds+['macro','micro','all_micro'],by+[means[a],np.concatenate(parts,1).mean(1),sum(v.sum(1) for v in parts)/total]):
            if d=='all_micro' and t!='amazon':continue
            for s,z in zip(cd.seeds+['mean'],[*x,x.mean(0)]):records['scores'].append([t,j,d,a,s,*np.round(z,8)])
    point,rep=bootstrap(ids,avg,list(avg))
    accounts=np.unique(np.concatenate(ids))
    for a in avg:
        for b in (avg if a=='prefix' else ['local']):
            if a==b:continue
            low,hi=np.percentile(rep[a]-rep[b],[2.5,97.5],axis=0)
            diff=means[a]-means[b];jack=np.zeros((len(accounts),3))
            for u,va,vb in zip(ids,avg[a],avg[b]):
                delta=va-vb;mu=delta.mean(0)
                jack+=mu/3
                jack[np.searchsorted(accounts,u)]+=(mu-delta)/(len(u)-1)/3
            for i,key in enumerate(['MRR','HR10','NDCG10']):
                records['pairs'].append([t,j,a,b,key,*np.round([point[a][i]-point[b][i],low[i],hi[i],
                    *diff[:,i],jack[:,i].min(),jack[:,i].max()],8),int(sum(diff[:,i]>1.e-10))])
    print(t,j,'prefix',means['prefix'].mean(0).round(5),flush=True)
def main():
    folder=root/'confirm';folder.mkdir(exist_ok=True)
    records=defaultdict(list)
    for t in ['amazon','douban','expanded']:
        ds=cd.clients.get(t) or cd.domains(t)
        stage={j:([],defaultdict(list),[]) for j in (4,5)}
        for d in ds:
            buff={j:[] for j in (4,5)}
            for s in cd.seeds:
                hist=[load(t,d,s,3)]
                for j in (4,5):
                    p,w=load(t,d,s,j)
                    ids,store,total=stage[j]
                    if not buff[j]:ids.append(p.uid);total.append(int(p.all_n))
                    else:assert np.array_equal(p.uid,ids[-1])
                    buff[j].append(evaluate(t,d,s,j,hist,p,w,records))
                    if j==4:hist.append((p,w))
            for j in (4,5):
                for k in buff[j][0]:stage[j][1][k].append(np.stack([r[k] for r in buff[j]]))
            print(t,d,flush=True)
        for j,(ids,store,total) in stage.items():summarize(t,j,ids,store,sum(total),records)
    fields=dict(scores='data period domain arm seed MRR HR10 NDCG10',
       pairs='data period arm reference metric delta low high seed42 seed2026 seed2027 min_delete max_delete positive',
       quality='data period domain seed arm source active auc',
       actions='data period domain seed arm n contests open useful harmful open_useful open_harmful',
       cohort='data period domain seed arm cohort n dMRR dHR dNDCG')
    for key in records:write(folder,key,fields[key],records[key])
if __name__=='__main__':main()
