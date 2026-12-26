"""Model excess utility relative to a matched placebo, with local-only scores frozen.
Projection and all decision features at inference use prefix data only.
"""
import sys,json,time
import numpy as np
import torch
from ev_fit import frames,seeds,tests,read,cfg,home,permutation,rank,gpu,fit,path,rm
def load(tag,s,d,j,train):
    p=read(tag,s,d,j,train)
    fitted=json.loads(cfg(tag,s).read_text())
    p.strong=p.anchor+fitted['local_knn']['coef'][0]*p.loc
    # Predict the component of votes already represented in the local ranking.
    # Weighted by the local choice probability, shrink the correlation matrix.
    pi=p.strong.softmax(1)
    F=torch.stack([p.strong,p.loc,p.r],2)
    F=F-(F*pi[:,:,None]).sum(1,keepdim=True)
    F=F/((F.square()*pi[:,:,None]).sum(1,keepdim=True)+1e-5).sqrt()
    WT=F.transpose(1,2)*pi[:,None,:]
    M=WT@F
    M.diagonal(dim1=1,dim2=2).add_(.1)
    V=torch.stack([a.raw for a in p.cases],2)
    R=V-F@torch.linalg.solve(M,WT@V)
    R=R-(R*pi[:,:,None]).sum(1,keepdim=True)
    for b,v in zip(p.cases,R.unbind(2)):
        b.residual=v
        # The remaining correlation with observable recent-interest scores, and
        # uncertainty at the local Top 10 boundary are available before prediction.
        top=p.strong.topk(11,dim=1)
        gap=top.values[:,9]-top.values[:,10]
        exp=(v.square()*pi).sum(1)
        gap_top=(top.values[:,0]-top.values[:,1])
        b.X=torch.cat([b.feat,(gap*6)[:,None],gap_top[:,None],(2*exp.sqrt())[:,None]],1).clamp(-2.,2.)
        if train:
            b.u=v.gather(1,p.target[:,None]).flatten() # zero-step derivative of positive log likelihood
            b.info=exp # negative second derivative
    return p
def gain(training):
    # A regularized linear prediction of incremental recommendation gain, not an identity label.
    # Fit a quadratic expansion of the local conditional choice objective. Subtract
    # mean gain from the placebo channel, so predictable generic shifts do not earn credit.
    H=0;g=0
    for p in training:
        a,b=p.cases
        for v,sign in [(a,1.),(b,-1.)]:
            g=g+sign*v.X.T@v.u
            H=H+v.X.T@(v.X*v.info[:,None])
    H.diagonal().add_(24.)
    return torch.linalg.solve(H,g).cpu().tolist()
def policy(p,key,coeff,swap=False,perm=None):
    b=p.cases[int(swap)]
    if key=='surplus':scale=(b.X@coeff).clip(0.,1.)
    elif key=='fixed':scale=coeff[0].expand(len(p.uid))
    else:scale=coeff[0]*(b.X@coeff[1:]+p.age*.5).sigmoid()
    if perm is not None:scale=scale[perm]
    return p.strong+scale[:,None]*b.residual
def train(tag,s):
    fn=home/'gain_models'/tag/f'{s}.json'
    if fn.exists():return json.loads(fn.read_text())
    st=time.time();torch.cuda.reset_peak_memory_stats()
    panels=[load(tag,s,d,j,True) for d,j in frames(tag,rm.folds[tag][1])]
    result={'through':max(int(p.day.max()) for p in panels),'surplus':gain(panels)}
    for key in ['fixed','residual']:
        k=0 if key=='fixed' else panels[0].cases[0].X.shape[1]
        result[key]=fit(panels,lambda p,w:policy(p,key,w),[.25]+[0.]*k,np.r_[16.,np.full(k,6.)],[(0.,3.)]+[(-3.,3.)]*k)
    result.update(seconds=time.time()-st,peakMB=torch.cuda.max_memory_allocated()/1.e6)
    fn.parent.mkdir(parents=True,exist_ok=True);fn.write_text(json.dumps(result,indent=1))
    return result
def admission(p,z,ctrl=False):
    # A top-10 challenger also needs above-background peer support if it is to enter.
    # Reorder within each set by the learned scores, with no label-based exceptions.
    base=p.strong;support=p.cases[int(ctrl)].raw
    prior=base.argsort(dim=1,descending=True,stable=True).argsort(1)<10
    allow=prior | (support>0)
    top=z.masked_fill(~allow,-torch.inf).argsort(dim=1,descending=True,stable=True).argsort(1)<10
    return rank(p,z+100*top)
@torch.no_grad()
def previous(tag,s,d,j):
    import rel_inject as ri
    t=rm.folds[tag][0]
    state=rm.source(t,d,s,j)
    b=rm.batch(t,d,j,s,state,False)
    b.table=state['out.weight'][b.cols]
    rm.prepare(b,json.loads(rm.setting(tag,s).read_text()))
    ri.project(b)
    w=gpu(np.array(json.loads(ri.file(tag,s).read_text())['safe_main']['coef'],'f'))
    return rank(b,ri.apply(b,w,'safe')[0])
@torch.no_grad()
def predict(test,s,w):
    tag,js=tests[test];tag='a18' if tag=='return' else tag
    for d,j in frames(tag,js):
        fn=path(test,s,d,j,'gain')
        if fn.exists():continue
        p=load(tag,s,d,j,False);assert w['through']<p.cut
        res={};g=np.random.default_rng(8755+s*12+j)
        for k in ['fixed','surplus','residual']:
            coef=gpu(np.asarray(w[k] if k=='surplus' else w[k]['coef'],'f'))
            for wrong in (False,True):
                name=k+('_swap' if wrong else '')
                z=policy(p,k,coef,wrong)
                res[name]=rank(p,z)
                if k=='residual':res[name.replace('residual','guard')]=admission(p,z,wrong)
            if k=='fixed':continue
            rr=[];gg=[]
            for _ in range(32):
                z=policy(p,k,coef,perm=permutation(p,g))
                rr.append(rank(p,z))
                if k=='residual':gg.append(admission(p,z))
            res[k+'_shuffle']=np.stack(rr)
            if gg:res['guard_shuffle']=np.stack(gg)
        res['residual_fixed']=res['fixed']
        if test not in rm.folds:res['old_safe']=previous(tag,s,d,j)
        fn.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(fn,**res)
    print(test,s,flush=True)
if __name__=='__main__':
    for test in sys.argv[1:] or list(rm.folds):
        tag=tests[test][0]
        for s in seeds:predict(test,s,train('a18' if tag=='return' else tag,s))
