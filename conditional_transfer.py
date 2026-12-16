"""Source-specific residual calibration. Fit only on inner training leave-outs."""
import json, sys, time, pickle
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from study_data import SCENES,path,train_matrix,candidates,rank,metrics
from item_evidence import ItemEvidence,source_view
from mechanism import encode,HL_HF,Discriminator
from entropy_prior import catalogue_scale

history=Path('../Federated-Cross-Domain-Recommendation/private')

def neural(scene,seed,d,n,m,x,folder):
    idx=SCENES[scene].index(d)
    if scene=='FKCB':
        parent=history/('runs' if seed==42 else 'stage2/runs')
        run,=parent.glob(f'matched-fixed-{seed}-*')
        weights,=(run/'weights/domain_FKCB').glob('FedHCDR_seed*')
        ue,ve,us,vs,head=encode(weights,idx,n,m,folder,False)
    else:
        if seed==42:
            run,=(folder.parents[2]/'runs').glob(scene+'-FedHCDR-42-*')
        else:
            run=Path('private/bmm2026')
        weights,=(run/'weights'/('domain_'+scene)).glob('FedHCDR_seed*')
        state=torch.load(weights/f'client{idx}.pt',map_location='cpu',weights_only=True)
        model=HL_HF(n,m,SimpleNamespace(cuda=False,gpu='0',n_rw=128)).eval()
        model.load_state_dict(state['model'])
        head=Discriminator(128)
        head.load_state_dict(state['scorer'])
        with (folder/'prep_data/HL_HF_graph_data.pkl').open('rb') as f:
            uu,vv,walk,_=pickle.load(f)
        model.graph_convolution_hi(uu,vv)
        model.graph_convolution_lo(uu,vv,walk)
        ue,ve,us,vs=model.hi_model.U_e,model.hi_model.V_e,model.lo_model.U_s,model.lo_model.V_s
    linear=(ve+vs)@head.fc.weight[0,128:]
    tau,z,mass=catalogue_scale(ue,ve,us,vs,linear,x.sum(0).A1,scene!='FKCB')
    def apply(cand):
        out=[]
        for i,c in enumerate(np.array_split(cand,np.arange(32,n,32))):
            raw=linear[c]
            if scene=='FKCB':
                u=slice(i*32,(i+1)*32)
                raw=raw+((ue[u,None]*ve[c]).sum(-1)+(us[u,None]*vs[c]).sum(-1))/128**.5
            out.append(raw.numpy())
        score=np.concatenate(out)
        lognet=score*tau[:,None]-z[:,None]
        return score,np.logaddexp(lognet,np.log(mass[cand]))-np.log(2)
    return apply,run.name

def ease(x,candidates_by_split,lam):
    # Woodbury form of EASE, including the zero-diagonal constraint.
    gram=(x@x.T).toarray().astype(np.float64)
    gram.flat[::len(gram)+1]+=lam
    inv=cho_solve(cho_factor(gram),np.eye(len(gram)))
    t=(x.T@inv).astype(np.float32)
    denom=1-np.asarray(x.T.multiply(t).sum(1)).ravel()
    rows=np.arange(x.shape[0])[:,None]
    result={}
    for k,c in candidates_by_split.items():
        # Only gather scores for the fixed candidate list.
        result[k]=x[rows,c].toarray()-lam*t[c,rows]/denom[c]
    return result

def fit(offset,features):
    # Nonnegative coefficients do not reward a consistently adversarial source.
    def objective(w):
        scores=offset+features@w
        normalizer=logsumexp(scores,axis=1)
        grad=np.exp(scores-normalizer[:,None])
        grad[:,0]-=1
        return ((normalizer-scores[:,0]).mean()+.005*w@w,
                np.einsum('ij,ijk->k',grad,features)/len(scores)+.01*w)
    return minimize(objective,np.zeros(features.shape[-1]),jac=True,method='L-BFGS-B',
                    bounds=[(0,None)]*features.shape[-1]).x

def evidence(x,views,sets,permutation=None):
    output={k:[] for k in sets}
    for view in views.values():
        model=ItemEvidence(x,view)
        if permutation is not None:
            null=ItemEvidence(x,view[permutation])
            null.kappa=model.kappa
            model=null
        for k,cand in sets.items():
            blocks=[]
            for s in range(0,len(cand),64):
                c=cand[s:s+64]
                u=np.arange(s,s+len(c))
                observed=x[u[:,None],c].toarray()
                blocks.append(model.score(u,c,observed))
            output[k].append(np.concatenate(blocks))
    return {k:np.stack(v,axis=-1) for k,v in output.items()}

def inner(x,rng):
    users=np.arange(x.shape[0])
    target=np.array([rng.choice(x.indices[s:t]) for s,t in zip(x.indptr,x.indptr[1:])])
    left=x.copy()
    left[users,target]=0
    left.eliminate_zeros()
    pool=rng.integers(x.shape[1],size=(len(users),99))
    bad=x[users[:,None],pool].toarray()>0
    while bad.any():
        pool[bad]=rng.integers(x.shape[1],size=bad.sum())
        bad=x[users[:,None],pool].toarray()>0
    return left,np.column_stack([target,pool])

def prior(x,c):
    return np.log1p(x.sum(0).A1[c])

@torch.no_grad()
def run(scene,seed,phase):
    start=time.perf_counter()
    rng=np.random.default_rng(seed)
    domains=SCENES[scene]
    matrices={d:train_matrix(path(scene,d)) for d in domains}
    views={d:source_view(x) for d,x in matrices.items()}
    summary={}
    out=Path('private/results')/f'{scene}-{seed}'
    out.mkdir(parents=True,exist_ok=True)
    for d,x in matrices.items():
        n,m=x.shape
        outside={k:v for k,v in views.items() if k!=d}
        left,hold=inner(x,rng)
        counts=np.diff(x.indptr)
        # Source value conditional on a fixed local baseline. Scaling 100 only changes units.
        local_inner=100*ease(left,{'held':hold},100)['held']
        offset=prior(left,hold)
        local_weight=fit(offset,local_inner[:,:,None])[0]
        scores=offset+local_weight*local_inner
        ext=evidence(left,outside,{'held':hold})['held']
        coef=fit(scores,ext)
        uniform=fit(scores,ext.mean(2,keepdims=True))[0]
        # Iteration 2: preserve the pure local ranking, estimate its score scale
        # from the inner task before fitting source-specific conditional utility.
        transformed=np.arcsinh(local_inner)
        slope=fit(np.zeros_like(offset),transformed[:,:,None])[0]
        anchor=slope*transformed if scene!='FKCB' else offset
        beta=fit(anchor,ext)
        gamma=fit(anchor,ext.mean(2,keepdims=True))[0]
        # Split by target training history; never use held-out labels as gates.
        membership=np.diff(left.indptr)>np.median(np.diff(left.indptr))
        strata=np.stack([fit(anchor[membership==g],ext[membership==g]) for g in (False,True)])
        cand=candidates(scene,d,phase)
        apply,run_id=neural(scene,seed,d,n,m,x,path(scene,d))
        net,blend=apply(cand)
        base=prior(x,cand)
        e=ease(x,{phase:cand},100)[phase]
        alt=ease(x,{phase:cand},500)[phase]
        features=evidence(x,outside,{phase:cand})[phase]
        perm=rng.permutation(n)
        while np.any(perm==np.arange(n)):
            perm=rng.permutation(n)
        shuffled=evidence(x,outside,{phase:cand},perm)[phase]
        local=100*local_weight*e
        logp=base-logsumexp(np.log1p(x.sum(0).A1))
        combined=blend+local
        conditions={'backbone':net,'pop':base,'ease100':e,'ease500':alt,'prior':blend,
                    'previous':blend+features.mean(-1),'previous_null':blend+shuffled.mean(-1),
                    'local':combined,'equal':combined+features.mean(-1),
                    'uniform':combined+uniform*features.mean(-1),'conditional':combined+features@coef,
                    'null':combined+shuffled@coef,'no_net':logp+local+features@coef,
                    'pop_local':logp+local,'no_ease':blend+features@coef}
        ref=slope*np.arcsinh(e*100) if scene!='FKCB' else blend
        personalized=(features*strata[membership.astype(int),None,:]).sum(-1)
        conditions.update(reference=ref,calibrated=ref+features@beta,
                          aligned_mean=ref+features.mean(-1),shared_scale=ref+gamma*features.mean(-1),
                          equal_null=ref+shuffled.mean(-1),misaligned=ref+shuffled@beta,stratified=ref+personalized,
                          ease_anchor=slope*np.arcsinh(e*100)+features@beta,
                          prior_anchor=blend+features@beta)
        ranks={k:rank(v) for k,v in conditions.items()}
        np.savez_compressed(out/f'v2-{phase}-{d}.npz',counts=counts,**ranks)
        summary[d]=dict(run=run_id,beta=beta.tolist(),gamma=gamma,slope=slope,strata=strata.tolist(),weights=dict(zip(outside,coef)),uniform=uniform,local=local_weight,
                        metrics={k:metrics(r) for k,r in ranks.items()})
    avg={k:np.mean([v['metrics'][k] for v in summary.values()],axis=0).tolist() for k in ranks}
    report=dict(domains=summary,avg=avg,seconds=time.perf_counter()-start,seed=seed,scene=scene,split=phase)
    dest=Path('study')/f'v2-{scene}-{seed}-{phase}.json'
    dest.parent.mkdir(exist_ok=True)
    with dest.open('x') as f:json.dump(report,f,indent=2)
    print(scene,seed,phase,{k:round(v[0],3) for k,v in list(avg.items())[-8:]},round(report['seconds']),flush=True)

if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(3):
        run(sys.argv[1],int(sys.argv[2]),sys.argv[3])
