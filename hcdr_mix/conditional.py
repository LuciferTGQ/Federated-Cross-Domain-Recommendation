"""Fit only the extra source term, conditioning on a frozen local ranking.
No direct neural training logits for masked edges: the encoders have seen these edges.
"""
from masked import (Path,sys,os,np,torch,json,F,tensor,read_train,freeze,inputs,
                    metric,kernel,local_k,make_features,select)
from bridge import local

def train(x,offset):
    w=x.new_zeros(x.shape[-1],requires_grad=True)
    opt=torch.optim.LBFGS([w],max_iter=40,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss=-F.log_softmax(offset+x@w,1)[:,0].mean()+.001*w.square().sum()
        loss.backward()
        return loss
    with torch.enable_grad():opt.step(closure)
    return w.detach()

@torch.no_grad()
def one(scene,seed,split):
    root=Path('private/hcdr-v2'+('-fkcb' if scene=='FKCB' else '')).resolve()
    out=root/f'conditional-{seed}'
    out.mkdir(exist_ok=True)
    plan=out/'fit.json'
    weights={} if split=='valid' else json.loads(plan.read_text())
    neural=json.loads((root/f'residual-{seed}'/'ref.json').read_text())['neural']
    cwd=Path.cwd()
    os.chdir(root/'src')
    domains=['Book','Movie','Music'] if scene=='BMM' else ['Food','Kitchen','Clothing','Beauty']
    messages=[[],[]]
    result={}
    refs=[]
    for j,d in enumerate(domains):
        x,*_=read_train(scene,d)
        messages[0].append(kernel(local_k(x)))
        low,rating=freeze(scene,d,j,x,root,f'D-{seed}')
        messages[1].append(kernel(low))
        u,it=inputs(scene,d,split)
        refs.append(local(x)[u[:,None],it]+neural*rating[u[:,None],it])
        del rating,x
    for j,d in enumerate(domains):
        x,u,i,neg=read_train(scene,d)
        q=inputs(scene,d,split)
        if split=='valid':
            weights[d]={}
            rng=np.random.default_rng(seed+j*531)
            parts=[np.flatnonzero(u==a) for a in range(len(x))]
            draws=[rng.choice(p,min(len(p),4),replace=False) for p in parts]
            folds=[np.array([p[k] for p in draws if k<len(p)]) for k in range(4)]
        for permute in [False,True]:
            ks=[]
            for bank in messages:
                for l,k in enumerate(bank):
                    if l==j:continue
                    if permute:
                        p=tensor(np.random.default_rng(seed+l*251).permutation(len(x)))
                        k=k[p][:,p]
                    ks.append(k)
            modes=['shuffled'] if permute else ['domain','personal','equal','graph','encoder']
            if split=='valid':
                rows=[]
                for ix in folds:
                    users=tensor(u[ix])
                    context=x.clone()
                    context[users,tensor(i[ix])]=0.
                    ids=tensor(np.column_stack([i[ix],neg[ix]]))
                    f=make_features(context,(users,ids),ks)
                    # Focus the same controls on the 10 most competitive local negatives.
                    hard=f[:,1:,1].topk(10).indices+1
                    keep=torch.cat([torch.zeros_like(hard[:,:1]),hard],1)
                    rows.append(f.gather(1,keep[:,:,None].expand(-1,-1,f.shape[-1])))
                    del context,f
                data=torch.cat(rows)
                offset=(.03+data[:,:,1].expm1()/10).log()
                for mode in modes:
                    z=select(data,mode,len(domains)-1)[:,:,3:].contiguous()
                    weights[d][mode]=train(z,offset).tolist()
                del data,rows
            f=make_features(x,q,ks)
            for mode in modes:
                z=select(f,mode,len(domains)-1)[:,:,3:]
                result.setdefault(mode,[]).append(metric(refs[j]+z@tensor(weights[d][mode])))
            del z,f
    os.chdir(cwd)
    if split=='valid':plan.write_text(json.dumps(weights,indent=2))
    for k,y in result.items():
        a=np.stack(y)
        np.save(out/f'{split}-{k}.npy',a)
        print(scene,seed,split,k,np.round(a.mean((0,1)),3),np.round(a.mean(1)[:,0],3),flush=True)

if __name__=='__main__':
    for scene in ['BMM','FKCB']:
        for seed in [42,2026,2027]:
            one(scene,seed,sys.argv[1])
