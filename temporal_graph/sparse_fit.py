"""One-way federated target-side training. No dense target warm start."""
from sparse_prepare import *
import gc
def load_target(d,config):
    path=store/d/config
    meta=json.loads((path/'counts.json').read_text())
    n=meta['items']
    with np.load(path/'history.npz') as z:
        x,t,gids=[torch.as_tensor(z[k],device='cuda',dtype=torch.long) for k in ('items','times','gids')]
    length=int((x!=n).sum(1).max())
    x=x[:,:length]; t=t[:,:length]
    groups=[]
    for left,right in zip(cuts,cuts[1:]):
        y=x[:,1:].masked_fill((t[:,1:]<left)|(t[:,1:]>=right),-1)
        groups.append((torch.where((y>=0).any(1))[0],y))
    frames=[None];tables=[None]
    torch.manual_seed(17)
    for j in (1,2,3):
        a,v,r,mask=torch.load(path/f'frame{j}.pt',weights_only=True,map_location='cpu')
        a,v,r,mask=[q.cuda() for q in (a,v,r,mask)]
        aug=None
        if j<3:
            vals=a.values()*(torch.rand_like(a.values())>=.05)
            z=torch.sparse_csr_tensor(a.crow_indices(),a.col_indices(),vals,size=a.shape,device='cuda')
            aug=(z,z.transpose(0,1).to_sparse_csr())
        frames.append(((a,a),(v,v),r,mask,aug))
        with np.load(path/f'table{j}.npz') as f:
            def to(k):return torch.as_tensor(f[k],device='cuda')
            mat=torch.zeros((n,n),dtype=torch.float16,device='cuda')
            mat[to('src').long(),to('dst').long()]=to('v').half()
            tx=to('x').long();deg=to('degree')
            tables.append(SimpleNamespace(a=mat,x=tx,lens=(tx<n).sum(1),warm=deg>0,freq=deg.log1p(),age=to('age')))
    ev={}
    for part in ['valid','test']:
        q=np.load(path/(part+'.npz'))
        c=np.column_stack(([v[-1] for v in records(d,part)],np.load(root/d/(part+'_neg.npy'))))
        ev[part]=tuple(torch.as_tensor(z,device='cuda') for z in (q['idx'].astype('int64'),c.astype('int64'),q['overlap']))
    return SimpleNamespace(path=path,name=d,n=n,x=x,gids=gids,frames=frames,tables=tables,groups=groups,ev=ev,meta=meta)
def source_inputs(b,seed,style='standard',refresh=False):
    # The source models and representation snapshots are fixed across all sparsity levels.
    msgs=[None,[],[],[]]
    for s in b.meta['sources']:
        pack=torch.load(store/'source'/f'{s}{seed}.pt',weights_only=True,map_location='cpu')
        if refresh:
            pack[-1]=torch.load(store/'source'/f'{s}{seed}_2014.pt',weights_only=True,map_location='cpu')
        for j,(ids,n,v) in enumerate(pack,1):
            x=torch.zeros((len(pp.idmap),64),device='cuda')
            x[ids.cuda()]=v.cuda()
            length=torch.zeros(len(pp.idmap),dtype=torch.long,device='cuda')
            length[ids.cuda()]=n.cuda()
            length=length[b.gids]
            true=x[b.gids]
            if style in ('white','personal'):
                # Correct feature anisotropy in the aligned population. Keep absent users exactly zero.
                ok=length>0
                q=true[ok];q=q-q.mean(0)
                cov=(q.T@q)/len(q)
                lam,vec=torch.linalg.eigh(cov)
                reg=lam.mean()*.25
                q=((q@vec)*(lam.clip(min=0)+reg).rsqrt())@vec.T
                true[ok]=8*F.normalize(q,dim=1)
            wrong=true.clone()
            for l in range(1,17):
                ix=torch.where(length==l)[0]
                if len(ix)>1:wrong[ix]=true[ix.roll(1)]
            tab=b.tables[j]
            owner,slot=torch.where(tab.x<b.n)
            it=tab.x[owner,slot]
            proto=torch.zeros(b.n,64,device='cuda').index_add_(0,it,true[owner])
            freq=torch.zeros(b.n,device='cuda').index_add_(0,it,(length[owner]>0).float())
            proto/=(freq[:,None]+4).sqrt()
            if style=='personal':
                # Score historical items using prototypes stripped of the query account.
                # Reliability is shrunk for very short prefixes. No candidate labels used.
                other=proto[it]-true[owner]/(freq[it,None]+4).sqrt()
                supported=freq[it]>(length[owner]>0).float()
                denom=torch.zeros(len(b.gids),device='cuda').index_add_(0,owner,supported.float())
                centered=other-proto.mean(0)
                def trust(query):
                    evidence=(query[owner]*centered).sum(1)/8
                    evidence=evidence.clamp(-3,3)*supported.float()
                    accum=torch.zeros_like(denom).index_add_(0,owner,evidence)
                    return 2*torch.sigmoid(accum/(denom+4).sqrt())/(1+tab.lens.float()/4).sqrt()
                msgs[j].append((true,wrong,proto,(trust(true),trust(wrong))))
            else:msgs[j].append((true,wrong,proto))
    return msgs

class Target(Joint):
    def __init__(self,b,method):
        # Bypass all dense data-derived priors of Joint.__init__.
        super().__init__(b,'sparse')
        self.anchored=True;self.kernel=True;self.method=method
        self.mode='anchorBag' if method.endswith('Bag') else 'bridge'
        if method.lower().endswith('personal'):self.mode='trust'
        self.prior=nn.Parameter(torch.tensor([.5,.5,.25,.25,.25,0.]))
        self.temp=nn.Parameter(torch.tensor(0.))
        nn.init.zeros_(self.graph_head.bias)
def rates(r):
    return (np.array([np.mean(1/r),np.mean(r<=10),np.mean((r<=10)/np.log2(1+r))])*100).tolist()
@torch.no_grad()
def evaluate(m,b,part,msgs,iv):
    m.eval()
    u,c,shared=b.ev[part]
    x=b.x[u]
    pos=(x!=b.n).sum(1)-1
    z=m.predict(x,u,m.encode(b.frames[3]))
    scores,_=m.score(z,x,u,torch.arange(len(u),device='cuda'),pos,3,msgs[3],intervene=iv)
    vals=scores.gather(1,c)
    r=1+(vals[:,1:]>vals[:,:1]).sum(1).cpu().numpy()
    f=1+(scores>vals[:,:1]).sum(1).cpu().numpy()
    return r,f,rates(r[shared.cpu().numpy()])
def train(b,method,seed,shared):
    path=b.path/(method+str(seed))
    if (path/'done.json').exists():return
    path.mkdir(exist_ok=True)
    start=time.time();torch.manual_seed(seed)
    m=Target(b,method).cuda()
    opt=torch.optim.Adam(m.parameters(),lr=.003)
    msgs=[None]*4 if method.startswith('local') else shared
    iv='wrong' if method.startswith('wrong') else 'real'
    history=[];best=-1;torch.cuda.reset_peak_memory_stats()
    for rnd in range(1,26):
        cooling.cool()
        m.train()
        batches=[]
        for j,(ix,y) in enumerate(b.groups):
            for u in ix[torch.randperm(len(ix),device='cuda')].split(896):batches.append((j,u))
        for idx in torch.randperm(len(batches)).tolist():
            j,u=batches[idx]
            x=b.x[u,:-1];y=b.groups[j][1][u]
            opt.zero_grad(set_to_none=True)
            f=m.encode(b.frames[j]);z=m.predict(x,u,f)
            ok=y>=0
            loss=F.cross_entropy(m.out(z[ok]),y[ok])
            if j:
                pick=ok.long().argmax(1)
                who=torch.arange(len(u),device='cuda')
                target=y[who,pick]
                # Include one-token prefixes; otherwise k=2 would never train this head.
                keep=b.tables[j].warm[target]
                if keep.any():
                    q=who[keep];label=target[q]
                    joint,_=m.score(z,x,u,q,pick[q],j,msgs[j],label,iv)
                    loss=loss+F.cross_entropy(joint,label)
                    del joint
                loss=loss+m.aux(u,None,b.frames[j],f)
            loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
        _,_,v=evaluate(m,b,'valid',msgs,iv)
        history.append(v)
        if v[0]>best:
            best=v[0];at=rnd
            torch.save(m.state_dict(),path/'best.pt')
        elif rnd-at>=4:break
    m.load_state_dict(torch.load(path/'best.pt',map_location='cpu',weights_only=True))
    result=dict(method=method,seed=seed,history=history,best=at)
    for part in ['valid','test']:
        for cond in (['own','cut','wrong'] if iv=='real' and msgs[3] else ['own']):
            r,f,v=evaluate(m,b,part,msgs,iv if cond=='own' else cond)
            result[part+cond]=v
            np.savez(path/(part+cond+'.npz'),sample=r,full=f)
    result.update(seconds=time.time()-start,MB=torch.cuda.max_memory_allocated()/1e6)
    (path/'done.json').write_text(json.dumps(result))
    print(b.name,b.path.name,method,seed,at,round(best,4),np.round(result['testown'],4),round(result['seconds'],1),flush=True)
def style_of(method):
    return next((v for v in ('personal','white') if method.lower().endswith(v)),'standard')
if __name__=='__main__':
    d=sys.argv[1]
    for config in sys.argv[2].split(','):
        b=load_target(d,config)
        for seed in map(int,sys.argv[3].split(',')):
            cache={}
            for method in sys.argv[4:]:
                if (b.path/(method+str(seed))/'done.json').exists():continue
                style=style_of(method)
                if style not in cache:cache[style]=source_inputs(b,seed,style)
                train(b,method,seed,cache[style])
            del cache
        del b;gc.collect();torch.cuda.empty_cache()
