"""Learn how much better a source fits its own receiver than a mismatched one.
No next-item outcome is used to train this alignment classifier.
"""
from trust_fit import (np, setup, root, read, cd, old, write, expit, minimize, contest,
                       rate_controls, assign, json, sys)
from credit_model import rank
def mismatch(t,d,s,j,p):
    folder=root/'wrong';folder.mkdir(exist_ok=True)
    path=folder/f'{t}_{d}_{s}_{j}.npz'
    if not path.exists():
        if t=='amazon':
            parent=cd.select_seed(s);v=cd.context(cd.origins[t][j],d,'swap')
            c=json.loads((parent/(d+'_gate.json')).read_text())['gate']
        else:
            v=cd.panel(t,d,s,j,True)
            c=json.loads((cd.pool/t/(d+str(s)+'_risks.json')).read_text())['long']
        g=cd.apply(v,c)[1]
        i=np.lexsort((v.col,-v.scores),axis=1)
        assert np.array_equal(p.col,np.take_along_axis(v.col,i,axis=1))
        msg=v.orig[np.arange(len(i))[:,None],i]*g[:,None,:]
        np.savez(path,A=msg,gate=g,feature=v.x)
    from types import SimpleNamespace
    with np.load(path) as f:return setup(SimpleNamespace(**{**vars(p),**dict(f)}))
def evidence(p,mode='full'):
    # Raw ungated votes: no change in gate scale can itself identify a source.
    A=p.A/p.gate[:,None,:].clip(min=1.e-12)
    tail=A.mean(1)
    score=(p.z-p.z.mean(1,keepdims=True))/p.z.std(1,keepdims=True).clip(min=.05)
    attrs=[tail,A.std(1),A[:,:10].mean(1)-tail,(score[:,:,None]*A).mean(1),
           (p.nn[:,:,None]*A).mean(1), (A>0).mean(1)]
    history=p.feature[:,:,2:6]
    u=(p.ctx-np.array([2.5,4,1,0.,1.]))/np.array([1,2,1,1,1])
    if mode=='prefix':return history
    if mode=='slate':return np.stack(attrs,2)
    return np.concatenate((history,np.stack(attrs,2),history[:,:,2:3]*u[:,None],history[:,:,3:4]*u[:,None]),2)
def learn(pos,neg):
    # Estimate a signal-to-placebo density ratio under balanced class priors.
    a=np.vstack((pos,neg))
    center=a.mean(0);sd=a.std(0).clip(min=.01)
    x=np.column_stack((np.ones(len(a)),((a-center)/sd).clip(-4,4)))
    y=np.arange(len(x))<len(pos)
    pen=np.sqrt(len(pos))*np.r_[0,np.ones(len(center))]
    def objective(w):
        z=x@w
        return np.logaddexp(0,z).sum()-y@z+.5*w@(pen*w),x.T@(expit(z)-y)+pen*w
    model=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    if not model.success:raise RuntimeError(model.message)
    return dict(center=center.tolist(),scale=sd.tolist(),beta=model.x.tolist(),n=len(pos))
def infer(x,c):
    z=((x-c['center'])/c['scale']).clip(-4,4)
    return c['beta'][0]+z@c['beta'][1:]
def source_odds(p,cfg,mode):
    x=evidence(p,mode)
    return np.column_stack([infer(x[:,k],c) for k,c in enumerate(cfg[mode])])
def estimate(history):
    cfg={}
    for mode in ['full','prefix','slate']:
        cfg[mode]=[]
        for k in (0,1):
            pair=[]
            for p,q in history:
                ok=p.prior&(p.gate[:,k]>0)&(q.gate[:,k]>0)
                pair.append([evidence(z,mode)[ok,k] for z in (p,q)])
            cfg[mode].append(learn(*[np.vstack(y) for y in zip(*pair)]))
    return cfg
def choices(p,cfg,q):
    r,X,head=contest(p)
    inc=(p.A[r,head[r,0]]-p.A[r,0]).clip(min=0)
    weight=inc/inc.sum(1,keepdims=True).clip(min=1.e-10)
    plain=X[:,1]>q
    dec={}
    for mode,name in [('full','aligned'),('prefix','prefix'),('slate','slate')]:
        l=(weight*source_odds(p,cfg,mode)[r]).sum(1)
        # Give credit for an above-chance identity match, no need to degrade large signals.
        dec[name]=X[:,1]*np.exp(l.clip(0,20))>q
        if mode=='full':
            dec['align_only']=l>0
            dec['align_or']=plain|(l>0)
            dec['align_and']=plain&(l>0)
    dec['evidence_only']=plain
    return r,X,dec
def switch(p):
    # Two exact permutations. Preserve every tail position from the original long arm.
    row=np.arange(len(p.y));y=p.y.clip(min=0)
    z=p.z+p.m
    full=p.base.copy();full[p.y>=0]=rank(z,p.col,y)[p.y>=0]
    pos=rank(z,p.col,np.zeros(len(y),int))
    lock=full.copy()
    move=(pos>1)&(pos<=10)
    lock[move&(full<pos)]+=1
    lock[move&(p.y==0)]=1
    return full,lock
def run(tags):
    from scipy.stats import rankdata
    dest=root/'align';dest.mkdir(parents=True,exist_ok=True)
    records=[];quality=[]
    for t in tags:
        for d in cd.clients[t]:
            for s in cd.seeds:
                prior=setup(read(t,d,s,3))
                hist=[(prior,mismatch(t,d,s,3,prior))]
                for j in [4,5]:
                    name=f'{t}_{d}_{s}_{j}'
                    cfg=estimate(hist)
                    with np.load(cd.root/'null'/t/str(s)/f'{d}{j-1}.npz') as f:
                        q=np.quantile(f['noise'].sum(2).max(1),.90)
                    (dest/(name+'.json')).write_text(json.dumps(dict(q=q,model=cfg)))
                    p=setup(read(t,d,s,j));w=mismatch(t,d,s,j,p)
                    r,X,probs=choices(p,cfg,q)
                    for k,z in rate_controls(p,r,X,probs['aligned']).items():probs['al_'+k]=z
                    base=old(t,d,s,j,p)
                    obs=assign(p,base,r,probs)
                    assert np.array_equal(obs['evidence_only'],base['test_long'])
                    full,lock=switch(p)
                    assert np.array_equal(full,base['long'])
                    idx,_,wrong=choices(w,cfg,q)
                    wrongfull,wronglock=switch(w)
                    assert np.array_equal(wrongfull,base['swap'])
                    for arm in ['aligned','align_or','align_only','prefix','slate','evidence_only']:
                        z=lock.copy();ix=r[probs[arm]];z[ix]=full[ix]
                        obs[arm+'_full']=z
                        z=wronglock.copy();ix=idx[wrong[arm]];z[ix]=wrongfull[ix]
                        obs[arm+'_wrong']=z
                    np.savez(dest/(name+'.npz'),**obs,al_random=probs['al_random'],al_stratified=probs['al_stratified'])
                    for arm,g in probs.items():
                        sign=1/base['long10'][r]-1/base['lock'][r]
                        records.append([t,d,s,j,arm,len(p.y),len(r),g.sum(),int((sign>0).sum()),int((sign<0).sum()),
                                        g[sign>0].sum(),g[sign<0].sum()])
                    for mode in cfg:
                        a,b=(source_odds(v,cfg,mode) for v in (p,w))
                        for k in range(2):
                            ok=(p.gate[:,k]>0)&(w.gate[:,k]>0);n=int(ok.sum())
                            ranks=rankdata(np.r_[a[ok,k],b[ok,k]])[:n]
                            auc=(ranks.sum()-n*(n+1)/2)/(n*n)
                            quality.append([t,d,s,j,mode,k,n,auc])
                    if j==4:hist.append((p,w))
            print(t,d,'done',flush=True)
    write(dest,'actions','data domain seed period arm n contests open useful harmful open_useful open_harmful',records)
    write(dest,'quality','data domain seed period mode source active auc',quality)
if __name__=='__main__':run(sys.argv[1:] or list(cd.clients))
