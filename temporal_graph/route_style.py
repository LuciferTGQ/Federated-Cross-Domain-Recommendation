"""Use independently estimated adoption profiles to modulate the ordered readout."""
from route_fit import *
def profiles(s,t):
    # Standardize relative to active accounts at the source only.
    h,r=matrix(s,t)
    f=h.sum(0).A1
    trend=np.log((r.sum(0).A1+1)/(f+2))
    count=h.sum(1).A1
    ok=count>0
    activity=np.log1p(count)
    X=np.stack([activity,np.log((r.sum(1).A1+.1)/(count+.2)),
                (h@np.log1p(f))/count.clip(min=1),(h@trend)/count.clip(min=1)],1)
    X=((X-X[ok].mean(0))/X[ok].std(0).clip(min=.01)).clip(-2,2)
    X[~ok]=0
    return X.astype('f'),count
def design(d,part,states,perm):
    u=np.load(cache/f'{d}_{part}_0.npz')['u']
    local=states[d][0][u]
    ext=np.zeros_like(local)
    n=np.zeros(len(u),'f')
    for j,s in enumerate(dom):
        if s==d:continue
        msg,L=states[s]
        ix=u.copy()
        if perm:
            rng=torch.Generator(device=dev).manual_seed(1000*perm+j)
            ids=np.asarray(list(ev[d]))
            relabel=np.arange(len(L))
            for k in range(1,17):
                pool=ids[L[ids]==k]
                if len(pool):relabel[pool]=pool[torch.randperm(len(pool),device=dev,generator=rng).cpu().numpy()]
            ix=relabel[u]
        ext+=msg[ix]
        n+=L[u]>0
    return local,ext/n.clip(min=1)[:,None]
def inputs(d,part):
    return np.array(features(d,part)[:,:,:6],dtype='f')
def fit_gate(d,states):
    w=np.array(json.loads((out/'weights.json').read_text())[d]['direction'][:6],'f')
    b=inputs(d,'train')
    L,E=design(d,'train',states,0)
    def solve(b,u,offset):
        x=(b[:,:,None,:]*u[:,None,:,None]).reshape(*b.shape[:2],-1)
        return residual(x*.25,offset).astype('f').reshape(u.shape[1],-1)*.25
    a=solve(b,L,b@w)
    y=b@w+np.einsum('bi,bji->bj',L@a,b)
    c=solve(b,E,y)
    return dict(local=a.tolist(),external=c.tolist())
def gate(x,feat,w):
    return np.einsum('bi,bji->bj',feat@np.asarray(w,'f'),x)
def evaluate(part,params,draws):
    states={s:profiles(s,end) for s in dom}
    for d in dom:
        obs={}
        b=inputs(d,part)
        z,alpha,y=input_scores(d,part)
        def ranks(m):
            val=z+alpha*(y+m)
            return 1+(val[:,:,1:]>val[:,:,:1]).sum(2)
        L,E=design(d,part,states,0)
        a=gate(b,L,params[d]['local'])
        obs['local']=ranks(0)
        obs['personal']=ranks(a)
        profile=np.asarray(json.loads((export/'fit.json').read_text())[d]['profile'],'f')
        for i in range(draws+1):
            _,E=design(d,part,states,i)
            c=gate(b,E,params[d]['external'])
            obs['style'+str(i)]=ranks(a+c)
            obs['external'+str(i)]=ranks(c)
            if i<=min(9,draws):
                j=raw(d,part,i)[0][:,:,3:5]@profile
                obs['taste'+str(i)]=ranks(a+j)
                obs['combo'+str(i)]=ranks(a+c+j)
            if i==0:
                for k,idx in [('timing',[0,1]),('order',[2,3,4,5])]:
                    keep=np.zeros_like(b)
                    keep[:,:,idx]=b[:,:,idx]
                    obs[k]=ranks(a+gate(keep,E,params[d]['external']))
        _,u,o=raw(d,part)
        np.savez(cache/f'{d}_{part}_style{draws}.npz',u=u,o=o,**obs)
        print(d,[(k,np.round([*(100/q).mean(1),np.mean(100/q)],3)) for k,q in obs.items() if k in ['local','personal','style0','taste0','combo0']],flush=True)
if __name__=='__main__':
    name=export/'style.json'
    if sys.argv[1]=='valid':
        states={s:profiles(s,cut) for s in dom}
        params={d:fit_gate(d,states) for d in dom}
        name.write_text(json.dumps(params,indent=1))
    evaluate(sys.argv[1],json.loads(name.read_text()),int(sys.argv[2]))
