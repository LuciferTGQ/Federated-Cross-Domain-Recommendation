"""Retrain external weights for simpler predecessors. Diagnostic only, not a reproduction of ProtoCF."""
from learn import *
from validate import learn
from evaluate import pair
names=['mean_dot','mean_dist','shrink_dot']
@torch.no_grad()
def check(scene,d,x,views):
    tr=torch.cat(list(episodes(scene,d,x,views,controls=True))).double()
    a,b=coeff[scene][d]['local']
    raw=tr[:,:,0]*a+tr[:,:,1]*b
    order=(raw+torch.rand(raw.shape,device='cuda',dtype=torch.double)*1e-9).topk(20,1).indices
    sel=(order==0).any(1)
    idx=order[sel].sort(1).values
    ks={}
    for j,k in enumerate(names):
        v=torch.cat([tr[:,:,:2],tr[:,:,2+j::3]],2)
        near=v[sel].gather(1,idx.unsqueeze(-1).expand(-1,-1,v.shape[2]))
        ks[k]=fit([(near,.8),(v,.2)],v.shape[2],learn[scene][d]['base'])
    print(scene,d,ks,flush=True)
    return ks
@torch.no_grad()
def assess(s,ds,xs,vs,params,split):
    vals={k:[] for k in names+['unit_fixed','cond']}
    for d,x in xs.items():
        u=torch.arange(x.shape[0],device='cuda')
        ids=tensor(np.array(get(panel(s,d,split),'ids'),dtype=np.int64))
        obs=tensor(x.toarray())[u[:,None],ids]
        scores={k:0. for k in names+['unit_fixed']}
        for j,src in enumerate(srcs(s,d)):
            o=ItemEvidence(x,vs[src])
            z,n,ss,norm,sq=map(tensor,(o.z,o.count,o.sums,o.norm,o.sq))
            dot=(z@ss.T)[u[:,None],ids]
            num=dot-obs*norm[:,None]
            den=(n[ids]-obs).clamp_min(1.)
            avg=num/den
            unshrunk=avg-.5*(sq[ids]-obs*(2*dot-norm[:,None]))/den.square()
            shrunk=num/(n[ids]-obs+float(o.kappa))
            for k,v in zip(names,[avg,unshrunk,shrunk]):
                scores[k]+=params[d][k][j+2]*v
            unit=torch.nn.functional.normalize(z)*norm.mean().sqrt()
            sums=tensor(x.toarray()).T@unit
            dot=(unit@sums.T)[u[:,None],ids]
            den=n[ids]-obs+float(o.kappa)
            length=unit.square().sum(1,keepdim=True)
            ext=(dot-obs*length)/den-.5*(sums.square().sum(1)[ids]-obs*(2*dot-length))/den.square()
            scores['unit_fixed']+=learn[s][d]['cond'][j+2]*ext
        q={k:v.cpu().numpy() for k,v in scores.items()}
        for seed in seeds:
            pop,cos,net,e,*_=batch(s,d,split,seed)
            a,b,*w=learn[s][d]['cond']
            base=a*pop+b*cos+cal[s][str(seed)]['c']*net
            q['cond']=e@np.asarray(w,np.float32)
            for k,v in q.items():vals[k].append(metric(base+v))
    vals={k:np.stack(v).reshape(len(ds),len(seeds),-1,3).swapaxes(0,1) for k,v in vals.items()}
    n=vals['cond'].shape[2]
    m=np.random.default_rng(2317).multinomial(n,np.full(n,1/n),size=3000).astype(float)
    print(s,split,{k:np.round(v.mean((0,1,2)),3).tolist() for k,v in vals.items()},flush=True)
    return dict(scores={k:info(v) for k,v in vals.items()},cond_minus={k:pair(vals['cond']-v,m) for k,v in vals.items() if k!='cond'})
if __name__=='__main__':
    torch.manual_seed(413)
    results={}
    for s,ds in scenes.items():
        xs={d:train_matrix(data(s,d)) for d in ds}
        vs={d:source_view(x) for d,x in xs.items()}
        weights={d:check(s,d,x,[vs[v] for v in srcs(s,d)]) for d,x in xs.items()}
        results[s]=dict(weights=weights)
        for split in ['valid','test','clean']:
            if s=='FKCB' or split!='clean':results[s][split]=assess(s,ds,xs,vs,weights,split)
    dump('prior.json',results)
