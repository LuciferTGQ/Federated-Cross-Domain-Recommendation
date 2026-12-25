"""Score all items before any retrieval. Do not re-rank. Use exactly the earlier
calibration and subtract the common (no memory) item intercept of the same net.
"""
from bridge_hybrid import *
import bridge_eval as ev
import bridge_stats as st
def projected(m,r,u,b,v,mem):
    h=r.q[:,:64];seq=b.last[u]
    _,w,delta=gate(m,h,v,u,seq,mem)
    return w,delta
def sparse_scores(v,sl,ws,zero):
    """Stream two full source channels, avoiding user-by-catalog files."""
    answer={k:torch.zeros_like(zero) for k in ws}
    for i,a in enumerate(v.data):
        value=gpu(a.W[sl].toarray())
        prior=gpu(a.pi).float()*gpu(a.mass[sl,None])
        value-=torch.log1p(prior/(.001+prior))
        for k,g in ws.items():answer[k].addcmul_(value,g[sl,i,None])
    return answer
@torch.no_grad()
def evaluate(b,stats,bank,s):
    dest=root/'sparse'/b.t/b.domain/str(s);dest.mkdir(exist_ok=True,parents=True)
    path=dest/f'{b.j}.npz'
    if path.exists():return
    start=time.time()
    meta=json.loads((ev.home(b.t,b.domain,s)/'params.json').read_text())
    w=[gpu(np.asarray(meta[k]['params'],'f')) for k in ['plain','blend']]
    z=b.z;ix=np.flatnonzero(z['y']>=0);rows=z['row'][ix];u=gpu(rows).long();y=gpu(z['y'][ix]).long()
    mem=memory(b,s,['real','wrong'])
    group={}
    for kind,arm in [('real','hybrid'),('wrong','hybridWrong')]:
        m=ev.read_net(b,s,arm)
        rep=ev.prepare(m,b,rows,{'main':('off',None)})['main']
        states={}
        for tag in (['real','wrong'] if kind=='real' else ['wrong']):
            g,delta=projected(m,rep,u,b,bank[tag],mem[tag])
            states[tag]=(g,delta)
        group[kind]=(m.strength,rep,states)
        del m
    layer,r,p=group['real']
    g,delta=p['real']
    sw,ds=p['wrong']
    wlayer,other,p2=group['wrong'];wrong,wd=p2['wrong']
    active=g>0
    mean=active*(g.sum(0)/active.sum(0).clip(min=1))[None,:]
    shuffled=g.clone()
    rng=np.random.default_rng(661)
    for k in (0,1):
        select=torch.where(active[:,k])[0]
        shuffled[select,k]=g[select[gpu(rng.permutation(len(select)))],k]
    def project(layer,r,delta,g):
        dh=g.mean(1,keepdim=True)*delta
        return dh,F.softplus(layer(r.q[:,:64]+dh))-r.scale[:len(g)]
    shifts={k:project(layer,r,delta,x) for k,x in [('real',g),('mean',mean),('shuffle',shuffled)]}
    shifts['swap']=project(layer,r,ds,sw)
    shifts['wrong']=project(wlayer,other,wd,wrong)
    scores={};items=torch.arange(b.n,device='cuda')
    def rec(k,a):
        # No change of heads, masks, item bias or calibration between interventions.
        bias=other.mean if k=='wrong' else r.mean
        for key,v in [('raw_'+k,a),(k,prior+(a-bias)*w[1][6])]:
            v[row,col]=-torch.inf
            ref=v.gather(1,y[sl,None])
            assert torch.isfinite(ref).all()
            rank=1+((v>ref)|((v==ref)&(items<y[sl,None]))).sum(1)
            scores.setdefault(key,[]).append(rank.cpu().numpy())
    for start_i in range(0,len(u),96):
        sl=slice(start_i,start_i+96)
        ids=rows[sl]
        seen=b.h[ids].tocoo();row=gpu(seen.row).long();col=gpu(seen.col).long()
        _,prior=ev.history_features(stats,ids,w)
        graph=ev.votes(b,ids)
        base=ev.raw(r,graph,sl)
        def shift(k,ref):
            dh,scale=shifts[k]
            return dh[sl]@ref.table[:64]+scale[sl]*graph
        rec('off',base)
        fields=sparse_scores(bank['real'],sl,dict(real=g,mean=mean,shuffle=shuffled),base)
        for key,v in fields.items():
            rec(key,base+shift(key,r)+v)
        rec('nogru',base+fields['real'])
        rec('nosource',base+shift('real',r))
        del fields
        fields=sparse_scores(bank['wrong'],sl,dict(swap=sw,wrong=wrong),base)
        rec('swap',base+shift('swap',r)+fields['swap'])
        rec('wrong',ev.raw(other,graph,sl)+shift('wrong',other)+fields['wrong'])
        del fields
    data={k:np.concatenate(v) for k,v in scores.items()}
    np.savez(path.with_suffix('.part.npz'),**data);path.with_suffix('.part.npz').replace(path)
    diag=dict(data=b.t,domain=b.domain,seed=s,period=b.j,active=int(active.sum()),
              mean=g[active].mean().item(),sd=g[active].std().item(),seconds=time.time()-start)
    path.with_suffix('.json').write_text(json.dumps(diag))
    print(b.t,b.domain,b.j,s,'gate',round(diag['mean'],3),round(diag['sd'],3),'s',round(diag['seconds']),flush=True)
def run(t,d,j):
    if all((root/'sparse'/t/d/str(s)/f'{j}.npz').exists() for s in ed.seeds):return
    b=bundle(t,d,j);stats=st.make(b.z)
    x=b.z['row'][b.z['y']>=0]
    bank={a:channel(b,a,gpu(x).long(),b.x) for a in ('real','wrong')}
    for s in ed.seeds:
        round_cooling.cool()
        evaluate(b,stats,bank,s)
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    for t in sys.argv[1:] or ed.domains:
        for d in ed.domains[t]:
            for j in (5,6):run(t,d,j)
