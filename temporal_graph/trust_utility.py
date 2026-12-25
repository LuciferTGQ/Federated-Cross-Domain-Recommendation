"""Can predictive utility, rather than identity, determine reliance on external knowledge?
Conditional next-item mixture, fitted on earlier revealed outcomes only.
"""
from trust_fit import setup,read,root,cd,np,json,minimize,expit,write,metrics
from trust_confirm import bootstrap,defaultdict
from credit_model import rank
from scipy.special import logsumexp

def features(p):
    # Summary before seeing the outcome, including active source quality, concentration,
    # agreement of the two forecasts, and disagreement with the local neural branch.
    z=p.z;v=p.z+p.m
    p.lp=z-logsumexp(z,axis=1,keepdims=True)
    p.mp=v-logsumexp(v,axis=1,keepdims=True)
    logp=p.lp;logm=p.mp
    distance=np.sum((np.exp(logm)-np.exp(logp))*(logm-logp),axis=1)
    consensus=np.sum((p.nn-np.mean(p.nn,1,keepdims=True))*p.m,axis=1)/p.z.shape[1]
    entropy=-(np.exp(logp)*logp).sum(1)
    p.X=np.column_stack([p.local_ctx,entropy,p.peer_ctx,distance,consensus,p.m[:,0],p.m.max(1)])
    return p
def advance(p):
    r=np.flatnonzero((p.y>=0)&(p.gate.sum(1)>0))
    return r,p.mp[r,p.y[r]]-p.lp[r,p.y[r]]
def observed(p):
    r,g=advance(p)
    use=p.prior[r]
    return p.X[r[use]],g[use]
def fit(hist,mode):
    x,g=[np.concatenate(v) for v in zip(*hist)]
    lo,hi={'constant':(0,0),'target':(0,9),'message':(9,x.shape[1]),'prefix':(0,x.shape[1])}[mode]
    x=x[:,lo:hi]
    mu=x.mean(0);sd=x.std(0).clip(min=.01)
    x=np.column_stack((np.ones(len(x)),((x-mu)/sd).clip(-3,3)))
    # Log likelihood of the two-expert mixture relative to the frozen local probability.
    # An identical prior of half weight on both experts, with shrinkage on feature slopes.
    penalty=np.r_[.25,np.ones(x.shape[1]-1)]
    def fun(b):
        v=x@b
        loss=(np.logaddexp(0,v)-np.logaddexp(0,v+g)).sum()+.5*b@(penalty*b)
        return loss,x.T@(expit(v)-expit(v+g))+penalty*b
    r=minimize(fun,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    if not r.success:raise RuntimeError(r.message)
    return dict(lo=lo,hi=hi,mu=mu.tolist(),sd=sd.tolist(),beta=r.x.tolist(),n=len(x))
def apply(x,w):
    x=x[:,w['lo']:w['hi']]
    return expit(w['beta'][0]+((x-w['mu'])/w['sd']).clip(-3,3)@w['beta'][1:])
def mix(p,u):
    val=u.clip(1.e-9,1-1.e-9)
    score=np.logaddexp(np.log1p(-val[:,None])+p.lp,np.log(val[:,None])+p.mp)
    return np.where(p.y>=0,rank(score,p.col,p.y.clip(min=0)),p.base)
def evaluate(t,d,s,j,h,p,tab,folder):
    models={k:fit(h,k) for k in ['prefix','message','target','constant']}
    common=(p.gate>0).any(1)
    weight={k:apply(p.X,w) for k,w in models.items()}
    weight['equal_strength']=np.full(len(p.y),weight['prefix'][common].mean())
    weight['binary']=(weight['prefix']>.5).astype(float)
    weight['long']=np.ones(len(p.y))
    weight['local']=np.zeros(len(p.y))
    outs={k:mix(p,u) for k,u in weight.items() if k not in ('local','long')}
    f=f'{t}_{d}_{s}_{j}'
    with np.load(root/'confirm'/(f+'.npz')) as a:
        outs.update(local=a['local'],long=a['long'],profile=a['prefix'])
    r,g=advance(p)
    out={}
    for k,rr in outs.items():
        out[k]=metrics(rr)
        if k in weight:
            w=weight[k]
            # Per-query gain in nats; omitted queries have zero mixture gradient.
            gain=np.log1p(w[r]*np.expm1(g))
            q=np.zeros(len(w))
            q[r]=gain
            tab['likelihood'].append([t,j,d,s,k,len(r),len(p.y),w[common].mean(),w[common].std(),q.mean(),gain.mean()])
    # Diagnostic. Is order by trust associated with actual predictive benefit?
    # Assign bins from all active queries, independent of relevance.
    v=weight['prefix']
    group=np.searchsorted(np.quantile(v[common],[.25,.5,.75]),v)
    for k in range(4):
        mask=common&(group==k)
        sub=mask[r]
        if mask.any():
            tab['bins'].append([t,j,d,s,k,mask.sum(),sub.sum(),v[mask].mean(),g[sub].sum()/mask.sum(),
                   *(out['long'][mask]-out['local'][mask]).mean(0)])
    (folder/(f+'.json')).write_text(json.dumps(models))
    np.savez(folder/(f+'.npz'),**outs)
    return out
def run():
    from trust_confirm import summarize
    folder=root/'utility';folder.mkdir(exist_ok=True)
    tab=defaultdict(list)
    for t in cd.clients:
        stage={j:([],defaultdict(list),[]) for j in (4,5)}
        for d in cd.clients[t]:
            buff={j:[] for j in (4,5)}
            for s in cd.seeds:
                hist=[observed(features(setup(read(t,d,s,3))))]
                for j in (4,5):
                    p=features(setup(read(t,d,s,j)))
                    ids,store,total=stage[j]
                    if not buff[j]:ids.append(p.uid);total.append(int(p.all_n))
                    else:assert np.array_equal(p.uid,ids[-1])
                    buff[j].append(evaluate(t,d,s,j,hist,p,tab,folder))
                    if j==4:hist.append(observed(p))
            for j in (4,5):
                for k in buff[j][0]:stage[j][1][k].append(np.stack([r[k] for r in buff[j]]))
            print(t,d,flush=True)
        for j,(ids,store,total) in stage.items():summarize(t,j,ids,store,sum(total),tab)
    # The reporting helper uses 'prefix' as the primary arm. Use explicit labels on export.
    fields=dict(scores='data period domain arm seed MRR HR10 NDCG10',
       pairs='data period arm reference metric delta low high seed42 seed2026 seed2027 min_delete max_delete positive',
       likelihood='data period domain seed arm n_active_hit n_all avg_weight std_weight gain_per_query gain_given_hit',
       bins='data period domain seed quartile n n_active_hit avg_weight long_gain_per_query dMRR dHR dNDCG')
    for k,rows in tab.items():
        for row in rows:
            for i,value in enumerate(row):
                if isinstance(value,str):row[i]={'prefix':'utility','profile':'prefix'}.get(value,value)
        write(folder,k,fields[k],rows)
if __name__=='__main__':run()
