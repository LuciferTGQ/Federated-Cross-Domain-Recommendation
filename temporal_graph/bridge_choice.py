"""Learn source use under the local model's actual catalog distribution.
The only fitted outcomes are period-4 first targets known before period 5.
No local top-K truncation. Frozen policy and calibration at both evaluation dates.
"""
from bridge_model import *
import bridge_eval as ev
import bridge_stats as st
import bridge_channels as bc
from bridge_trust import normalized
from renew_votes import cast
from scipy.optimize import minimize
from scipy.special import expit
import tempfile
folder=root/'choice'
retry=root/'choice_refit'
def channels(b,kind,u):
    # At the training origin include all resolved users, even if no transition
    # survives their bounded sequence; no new target enters peer preferences.
    if b.j!=4:return bc.read(b,kind,u)
    T=normalized(b.h)
    result=[]
    for i in (0,1):
        E=sp.load_npz(ed.directory(b.t,b.domain,4)/f'{kind}{i}.npz')
        v=cast(E,T,u,b.z['x'][u])
        W=sp.csr_matrix((v['values'],v['index'],v['offset']),shape=(len(u),b.n))
        result.append(NS(W=W,pi=v['pi'],mass=v['confidence'],eff=v['eff']))
    return result
def make_bank(b,kind,u):
    sources=channels(b,kind,u)
    x=b.z['x'][u]
    hist=np.stack([bc.selected(v,np.arange(len(u)),x) for v in sources],2)
    lag=b.z['length'][u,None]-1-np.arange(x.shape[1])
    keep=lag>=0
    recent=np.exp2(-.5*lag.clip(min=0))*keep
    mean=(hist*keep[:,:,None]).sum(1)/keep.sum(1)[:,None]
    last=(hist*recent[:,:,None]).sum(1)/recent.sum(1)[:,None]
    mass=np.column_stack([v.mass for v in sources])
    eff=np.column_stack([v.eff for v in sources])
    base=np.stack([mass,np.log1p(eff),mean,last-mean],2)
    return NS(sources=sources,x=gpu(base.astype('f')))
def raw_vote(bank,sl):
    m=[]
    for v in bank.sources:
        w=gpu(v.W[sl].toarray())
        bg=gpu(v.mass[sl,None])*gpu(v.pi)
        m.append(w-torch.log1p(bg/(.001+bg)))
    return torch.stack(m,2)
def design(a,m,x):
    # Candidate information from P_local only. y is not an input.
    p=a.softmax(1)
    enc=p[:,:,None]
    mu=(enc*m).sum(1)
    sigma=(enc*(m-mu[:,None,:]).square()).sum(1).sqrt()
    entropy=-(p*p.clamp_min(1.e-30).log()).sum(1)
    top=a.topk(2,dim=1)
    gap=top.values[:,0]-top.values[:,1]
    support=m[torch.arange(len(a),device='cuda'),top.indices[:,0]]
    extra=torch.stack([mu,sigma,support-mu,entropy[:,None].expand_as(mu),gap[:,None].expand_as(mu)],2)
    return torch.cat([x,extra],2),p
def fit(X,S,Y,slope):
    # S samples the full frozen local distribution, not uniform items.
    # Maximize sum(g.M_y - log mean(exp(g.M_i))) and shrink slopes.
    use=X[:,:,0]>0
    keep=use.any(1)
    S=S[keep].contiguous()
    Y=Y[keep]
    X=X[keep];use=use[keep]
    mu=X[use].mean(0);sd=X[use].std(0).clamp_min(.02)
    D=torch.eye(2,device='cuda')[None].expand(len(X),2,2)
    if slope:D=torch.cat([D,((X-mu)/sd).clamp(-3,3)],2)
    D=D.contiguous()
    zero=np.zeros(D.shape[-1])
    pen=np.r_[np.ones(2),np.full(len(zero)-2,4.)]
    def fun(x):
        g=torch.sigmoid(D@gpu(x.astype('f'))-1.)*use
        logits=(S*g[:,None,:]).sum(2)
        cost=(torch.logsumexp(logits,dim=1)-np.log(logits.size(1))-(Y*g).sum(1)).sum(dtype=torch.float64)
        d=(logits.softmax(1)[:,:,None]*S).sum(1)-Y
        grad=(D*(d*g*(1-g))[:,:,None]).sum((0,1))
        return cost.item()+.5*(pen*x)@x,grad.double().cpu().numpy()+pen*x
    r=minimize(fun,zero,method='L-BFGS-B',jac=True,options={'ftol':1.e-6,'maxiter':60})
    fallback=not r.success
    if fallback:
        # A near optimum can exhaust float32 line search precision. Continue the
        # identical objective on its fixed input, using double precision only here.
        Z=S.double();labels=Y.double();features=D.double()
        def exact(x):
            g=torch.sigmoid(features@gpu(x)-1.)*use
            logits=(Z*g[:,None,:]).sum(2)
            cost=(torch.logsumexp(logits,dim=1)-np.log(logits.size(1))-(labels*g).sum(1)).sum()
            d=(logits.softmax(1)[:,:,None]*Z).sum(1)-labels
            grad=(features*(d*g*(1-g))[:,:,None]).sum((0,1))
            return cost.item()+.5*(pen*x)@x,grad.cpu().numpy()+pen*x
        r=minimize(exact,r.x,method='L-BFGS-B',jac=True,options={'ftol':1.e-10})
        if not r.success:raise RuntimeError(r.message)
    return dict(refined=fallback,mu=mu.tolist(),sd=sd.tolist(),coef=r.x.tolist(),n=int(len(X)),cost=r.fun,ok=bool(r.success),message=str(r.message))
def infer(X,model):
    b=np.array(model['coef'])
    val=b[:2]-1.
    if len(b)>2:val=val+((X-model['mu'])/model['sd']).clip(-3,3)@b[2:]
    return expit(val)*(X[:,:,0]>0)
def frozen_catalog(b):
    if b.t!='amazon':return np.ones(b.n,bool)
    base=Path('private/renew/frames')
    key=lambda y:(base/str(y)/b.domain/'catalog').read_bytes().splitlines()
    seen=set(key(2017))
    return np.array([v in seen for v in key(2018)])
@torch.no_grad()
def predict(b,us,s,banks,stats,where):
    z=b.z;j=b.j
    dest=where/b.t/b.domain/str(s)
    dest.mkdir(exist_ok=True,parents=True)
    cfg=dest/'fit.json';target=dest/f'{j}.npz'
    if (cfg if j==4 else target).exists():return
    start=time.time()
    rows=z['row'][us];y=gpu(z['y'][us]).long()
    c=json.loads((ev.home(b.t,b.domain,s)/'params.json').read_text())
    w=[gpu(np.asarray(c[k]['params'],'f')) for k in ['plain','blend']]
    m=net(b,s) if j==4 else ev.read_net(b,s,'local')
    loc=ev.prepare(m,b,rows,{'off':('off',None)})['off']
    if j==4:avail=gpu(frozen_catalog(b))
    else:
        other=ev.read_net(b,s,'real')
        mem=memory(b,s,['real'])
        joint=ev.prepare(other,b,rows,dict(real=('gate',mem['real'])))['real']
    block=96 if j==4 else 128
    feats={k:[] for k in banks};sample=[];truth=[]
    # Stream temporary logits to bound peak host memory for large catalogs.
    panel=tempfile.TemporaryFile(dir=dest) if j!=4 else None
    gen=torch.Generator(device='cuda').manual_seed(201123)
    for i in range(0,len(us),block):
        sl=slice(i,i+block);u=rows[sl]
        _,prior=ev.history_features(stats,u,w)
        G=ev.votes(b,u)
        def local(r):
            a=prior+(ev.raw(r,G,sl)-r.mean)*w[1][6]
            h=b.h[u].tocoo()
            a[gpu(h.row).long(),gpu(h.col).long()]=-torch.inf
            if j==4:a[:,~avail]=-torch.inf
            return a
        a=local(loc)
        for key,v in banks.items():
            M=raw_vote(v,sl)
            X,p=design(a,M,v.x[sl])
            feats[key].append(X)
            if j==4:
                # One draw in each of 1024 strata, common origin across seeds.
                cdf=p.cumsum(1)
                q=(torch.arange(1024,device='cuda')[None,:]+torch.rand((len(a),1024),generator=gen,device='cuda'))/1024
                idx=torch.searchsorted(cdf,q*cdf[:,-1:]).clamp_max(b.n-1)
                sample.append(M.gather(1,idx[:,:,None].expand(-1,-1,2)))
                truth.append(M[torch.arange(len(a),device='cuda'),y[sl]])
                assert torch.isfinite(a.gather(1,y[sl,None])).all()
        if j!=4:
            np.save(panel,a.cpu().numpy())
            np.save(panel,local(joint).cpu().numpy())
    feats={k:torch.cat(v) for k,v in feats.items()}
    if j==4:
        S=torch.cat(sample);Y=torch.cat(truth)
        results={key:fit(feats['real'],S,Y,key=='personal') for key in ['constant','personal']}
        cfg.write_text(json.dumps(results))
        print(b.t,b.domain,s,j,'fit',len(us),[v['ok'] for v in results.values()],round(time.time()-start,1),flush=True)
        return
    pars=json.loads(cfg.read_text())
    X=feats['real'].cpu().numpy()
    g=infer(X,pars['personal'])
    alt=infer(feats['wrong'].cpu().numpy(),pars['personal'])
    uniform=infer(X,pars['constant'])
    # Controls only. Match the source mean or shuffle among the same active
    # source pattern and history-length stratum, keeping every inactive zero.
    mean=(g>0)*(g.sum(0)/(g>0).sum(0).clip(min=1))
    shuffle=g.copy()
    rng=np.random.default_rng(71081+s)
    code=(g[:,0]>0)+2*(g[:,1]>0)+4*np.floor(np.log2(z['length'][rows])).astype(int)
    for k in np.unique(code):
        idx=np.flatnonzero(code==k);shuffle[idx]=g[rng.permutation(idx)]
    weights={k:gpu(a.astype('f')) for k,a in dict(real=g,fixed=uniform,mean=mean,shuffle=shuffle,wrong=alt).items()}
    bucket={};items=torch.arange(b.n,device='cuda')
    panel.seek(0)
    for start_i in range(0,len(us),block):
        sl=slice(start_i,start_i+block)
        a=gpu(np.load(panel));pair=gpu(np.load(panel))
        def rec(k,x):
            ref=x.gather(1,y[sl,None])
            rank=1+((x>ref)|((x==ref)&(items<y[sl,None]))).sum(1)
            bucket.setdefault(k,[]).append(rank.cpu().numpy())
        rec('anchor',a);rec('dense',pair)
        M=raw_vote(banks['real'],sl)
        for k,v in weights.items():
            if k=='wrong':M=raw_vote(banks['wrong'],sl)
            delta=(M*v[sl,None,:]).sum(2)
            rec(k,a+delta)
            if k in ['real','fixed','wrong']:rec('joint' if k=='real' else 'joint_'+k,pair+delta)
    ranks={k:np.concatenate(v) for k,v in bucket.items()}
    with np.load(ev.home(b.t,b.domain,s)/f'{j}.npz') as f:
        panel.close()
        for arm,ref in [('anchor','local'),('dense','real')]:
            v=ranks.pop(arm);base=f[ref]
            ix=np.flatnonzero(v!=base)
            if len(ix):
                print('numerics',d,s,j,arm,len(ix),int(abs(v-base).max()),int(min(v[ix].min(),base[ix].min())),flush=True)
                assert np.max(abs(v-base))<=2 and np.minimum(v[ix],base[ix]).min()>128
    np.savez(target.with_suffix('.part.npz'),**ranks)
    target.with_suffix('.part.npz').replace(target)
    info=dict(data=b.t,domain=b.domain,period=j,seed=s,alpha=float(w[1][6]),seconds=time.time()-start,
              weight=[dict(source=k,mean=float(g[g[:,k]>0,k].mean()),sd=float(g[g[:,k]>0,k].std()),
                           fixed=float(uniform[:,k].max())) for k in (0,1)])
    target.with_suffix('.json').write_text(json.dumps(info))
    print(b.t,b.domain,s,j,'g',g[g>0].mean().round(3),g[g>0].std().round(3),round(time.time()-start,1),flush=True)
def run(t,d,j):
    jobs=[]
    for s in ed.seeds:
        home=folder/t/d/str(s)
        where=folder
        if (home/'fit.json').exists() and not all(r['ok'] for r in json.loads((home/'fit.json').read_text()).values()):
            where=retry
        if not (where/t/d/str(s)/('fit.json' if j==4 else f'{j}.npz')).exists():jobs.append((s,where))
    if not jobs:return
    b=bundle(t,d,j);z=b.z
    mask=z['y']>=0
    if j==4:mask &= z['target_day']<int(ed.load(t,d,5)['cut'])
    us=np.flatnonzero(mask)
    stats=st.make(z)
    banks={k:make_bank(b,k,z['row'][us]) for k in (['real'] if j==4 else ['real','wrong'])}
    for s,where in jobs:
        round_cooling.cool()
        predict(b,us,s,banks,stats,where)
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    for t in sys.argv[1:] or ed.domains:
        for d in ed.domains[t]:
            for j in (4,5,6):run(t,d,j)
