"""Learn from observed choices between competing local and transfer alternatives.
All fits are per recipient. No IDs, years or dataset identifiers enter the gate.
"""
from trust_cache import read, root, cd, write
from types import SimpleNamespace
import json, sys
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from sparse_summary import metrics

def setup(p):
    p.m=p.A.sum(-1)
    mask=p.gate>0
    w=p.gate/p.gate.sum(1,keepdims=True).clip(min=1.e-10)
    ag=(p.feature[:,:,2:]*w[:,:,None]).sum(1)
    centered=p.neural-p.neural.mean(1,keepdims=True)
    p.nn=centered/p.neural.std(1,keepdims=True).clip(min=.05)
    # Agreement between the neural and combined local score on the retrieved slate.
    corr=(p.nn*p.z).mean(1)/p.z.std(1).clip(min=.05)
    p.local_ctx=np.column_stack((p.ctx,p.z[:,0]-p.z[:,1],p.z[:,0]-p.z[:,9],corr))
    p.peer_ctx=np.column_stack((ag,mask.sum(1),p.gate.sum(1),p.m.std(1)))
    return p
def design(p,r,i,k):
    # i is ranked higher locally, k receives stronger votes. No relevance label here.
    gap=p.z[r,i]-p.z[r,k]
    votes=p.A[r,k]-p.A[r,i]
    diff=votes.sum(1)
    neural=p.nn[r,k]-p.nn[r,i]
    closer=p.dist[r,i]-p.dist[r,k]
    local=np.column_stack((neural,closer,p.local_ctx[r]))
    shared=np.column_stack((p.m[r,k]+p.m[r,i],np.abs(votes).sum(1)-diff,p.peer_ctx[r]))
    return np.column_stack((gap,diff,local,shared))
def historical(p,return_id=False):
    # The positive is allowed on either side. Train on all opposed pairs, including
    # narrow challenges that did not topple the incumbent. Weight both directions alike.
    rows=np.flatnonzero(p.prior&(p.y>=0)&(p.gate.sum(1)>0))
    r=np.repeat(rows,p.z.shape[1]);other=np.tile(np.arange(p.z.shape[1]),len(rows))
    i=np.minimum(p.y[r],other);k=np.maximum(p.y[r],other)
    ok=p.m[r,k]>p.m[r,i]+1.e-8
    r,i,k=r[ok],i[ok],k[ok]
    x=design(p,r,i,k)
    weight=1./(k+1)
    out=(x,(p.y[r]==k).astype(float),weight,len(np.unique(r)))
    return (out,p.uid[r]) if return_id else out
def merge(a,b):
    return (np.vstack([a[0],b[0]]),np.r_[a[1],b[1]],np.r_[a[2],b[2]],a[3]+b[3])
def matrix(x,index,mean,scale):
    return np.column_stack((np.ones(len(x)),((x[:,index]-mean)/scale).clip(-3,3)))
def train(h,kind):
    X,y,w,num=h
    index={'personal':range(2,X.shape[1]),'fixed':[], 'localctx':range(2,12),
           'peerctx':range(12,X.shape[1]),'margin':range(2),'direct':range(X.shape[1])}[kind]
    index=list(index)
    avg=np.average(X[:,index],axis=0,weights=w)
    sd=np.sqrt(np.average((X[:,index]-avg)**2,axis=0,weights=w)).clip(min=.05)
    x=matrix(X,index,avg,sd)
    mult=kind not in ('margin','direct')
    offset=X[:,1]-X[:,0]
    if mult:x*=X[:,1,None]
    # Effective scale is one observation per query. L2 shrinks toward unmodified transfer.
    w=w*(num/w.sum())
    reg=np.sqrt(num)
    def loss(beta):
        z=offset+x@beta
        return (w@(np.logaddexp(0,z)-y*z)+.5*reg*(beta@beta),x.T@(w*(expit(z)-y))+reg*beta)
    opt=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1.e-10})
    if not opt.success:raise RuntimeError(opt.message)
    return dict(index=index,mean=avg.tolist(),scale=sd.tolist(),beta=opt.x.tolist(),
                multi=mult,queries=num,pairs=len(y),regularization=reg)
def logit(X,c):
    x=matrix(X,c['index'],c['mean'],c['scale'])
    value=x@c['beta']
    return X[:,1]-X[:,0]+value*(X[:,1] if c['multi'] else 1.)
def contest(p):
    # A deterministic policy over ALL eligible queries. The label is used only later for diagnosis.
    slate=np.lexsort((p.col,-(p.z+p.m)),axis=1)[:,:10]
    r=np.flatnonzero((slate[:,0]!=0)&(slate==0).any(1))
    k=slate[r,0]
    X=design(p,r,np.zeros_like(r),k)
    return r,X,slate
def rate_controls(p,r,X,opened):
    # Counterfactual diagnostics only: match total interventions before observing labels.
    count=int(opened.sum())
    def top(score):
        keep=np.zeros(len(score),bool)
        keep[np.argsort(-score,kind='stable')[:count]]=True
        return keep
    ratio=X[:,0]/X[:,1].clip(min=1.e-9)
    strata=(p.gate[r,0]>0).astype(int)+2*(p.gate[r,1]>0).astype(int)
    for x in [X[:,0],X[:,1]]:
        strata=strata*4+np.searchsorted(np.quantile(x,[.25,.5,.75]),x)
    pstrat=np.bincount(strata,weights=opened)/np.bincount(strata).clip(min=1)
    return dict(quota_margin=top(X[:,1]-X[:,0]),quota_vote=top(X[:,1]),quota_scale=top(-ratio),
                random=np.full(len(r),opened.mean()),stratified=pstrat[strata])
def models(h,initial):
    return {**{k:train(h,k) for k in ['personal','fixed','direct','localctx','peerctx','margin']},
            'frozen':initial}
def forecast(p,cfg):
    r,X,slate=contest(p)
    logits={k:logit(X,c) for k,c in cfg.items()}
    probs={k:(z>0) for k,z in logits.items()}
    probs.update(rate_controls(p,r,X,probs['personal']))
    return r,slate,X,probs,logits
def old(t,d,s,j,p):
    name=f'{t}_{d}_{s}_{j}.npz'
    def pull(sub,keys):
        with np.load(cd.root/sub/name) as v:return {key:v[key] for key in keys}
    ans=pull('paired',['local','long','long10','admit','recent_split','swap'])
    ans.update(pull('guard',['lock']))
    ans.update(pull('threshold',['test_long']))
    ans['old_personal']=pull('profiles',['personal'])['personal']
    assert np.array_equal(p.base,ans['local'])
    return ans
def assign(p,base,r,probs):
    # A binary choice between two permutations with identical membership and tail.
    on,off=base['long10'],base['lock']
    outside=np.ones(len(on),bool);outside[r]=False
    assert np.array_equal(on[outside],off[outside])
    ans={}
    for name,g in probs.items():
        if g.dtype!=bool:continue
        rank=off.copy();rank[r[g]]=on[r[g]];ans[name]=rank
    return ans
def run(tags):
    folder=root/'first';folder.mkdir(exist_ok=True,parents=True)
    records=[]
    for t in tags:
        for d in cd.clients[t]:
            for s in cd.seeds:
                h=historical(setup(read(t,d,s,3)))
                init=train(h,'personal')
                for j in [4,5]:
                    p=setup(read(t,d,s,j));cfg=models(h,init)
                    f=folder/f'{t}_{d}_{s}_{j}.npz'
                    r,slate,X,probs,logits=forecast(p,cfg)
                    base=old(t,d,s,j,p);a=assign(p,base,r,probs)
                    f.with_suffix('.json').write_text(json.dumps(cfg))
                    np.savez(f,**a,idx=r,random=probs['random'],stratified=probs['stratified'],logits=logits['personal'])
                    for arm,mask in probs.items():
                        win=base['long10'][r];lose=base['lock'][r]
                        signal=1./win-1./lose
                        records.append([t,d,s,j,arm,len(p.y),h[3],len(r),mask.sum(),int((signal>0).sum()),
                            int((signal<0).sum()),mask[signal>0].sum(),mask[signal<0].sum()])
                    if j==4:h=merge(h,historical(p))
            print(t,d,'done',flush=True)
    write(folder,'actions','data domain seed period arm n historical_hits contests open useful harmful open_useful open_harmful',records)
if __name__=='__main__':run(sys.argv[1:] or list(cd.clients))
