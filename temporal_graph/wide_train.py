"""Expanded Amazon. Exact factored HCDR convolution, approximate walk diagonals, strict next event."""
from pulse_train import *
from wide_panels import cache,names
from types import MethodType
result=cache/'runs'
def csr(x):
    x=x.tocsr().astype('f');x.sort_indices()
    return sparse(x).to(device)
def product(pair,x):
    return hc.Propagate.apply(x,pair)
def graph_layer(self,x,edge):
    # Factor D^-1/2 H diag(p/d) H^T D^-1/2 without materializing the Gram matrix.
    z=x@self.weight
    pair,scale,diag=edge
    msg=product(pair,product(pair[::-1],z)*scale)
    sign=1 if self.mode=='low' else -1
    return (1+sign*self.beta)*z+sign*(msg-diag*z)+self.bias
def factor(h):
    row=h.sum(1).A1.clip(min=1)
    deg=h.sum(0).A1
    scale=(1-deg/h.nnz)/deg.clip(min=1)
    diag=h@scale
    mat=sp.diags(row**-.5)@h
    pair=(csr(mat),csr(mat.T))
    def col(x):return torch.tensor(x,dtype=torch.float32,device=device)[:,None]
    return (pair,col(scale),col(diag/row**2)),col(diag/row)
@torch.no_grad()
def frame(h,j):
    a,diag=factor(h)
    # The random-walk matrix is similar to the symmetric zero-diagonal operator.
    # For odd/even powers use E[(K^p z) * (K^q z)] with p+q=k and Rademacher z.
    pair,w,s=a
    rng=torch.Generator(device=device).manual_seed(400+j)
    x=torch.randint(2,(h.shape[0],128),device=device,generator=rng).float()*2-1
    rw=[torch.zeros(len(x),device=device)]
    for k in range(4):
        y=torch.sparse.mm(pair[0],torch.sparse.mm(pair[1],x)*w)-diag*x
        if k:rw.append((x*y).mean(1))
        rw.append(y.square().mean(1))
        x=y
    aug=None
    if j<3:
        mask=(torch.rand(w.shape,device=device,generator=rng)>.05)
        aug=(pair,w*mask,s)
    return a,factor(h.T.tocsr())[0],torch.stack(rw,1),torch.tensor(h.sum(1).A1>0,device=device),aug
def panel(d,j,pre=None):
    p=cache/f'{d}{j}';m=json.loads((p/'done.json').read_text())
    data=np.load(p/'queries.npz')
    b=SimpleNamespace(domain=d,n=m['items'],users=len(data['uid']),init=json.loads((export/'wide_init.json').read_text())[d]['time'])
    for k in ('x','pos','c','ix'):setattr(b,k,torch.as_tensor(data[k],device=device,dtype=torch.long))
    b.traces=torch.tensor(np.load(p/'style.npz')['traces'],device=device)
    for k,v in np.load(p/'context.npz').items():setattr(b,k,torch.tensor(v,device=device))
    b.frame=frame(sp.load_npz(p/'h.npz'),j) if pre is None else pre
    f=sp.load_npz(p/'f.npz')
    def norm(f):
        m=sp.diags(1/f.sum(1).A1.clip(min=1e-7))@f
        return (csr(m),csr(m.T))
    b.f=norm(f)
    b.b=norm(f.T.tocsr())
    b.graph=np.load(p/'rank.npy',mmap_mode='r')
    return on_device(b)
def init(b,mode,seed):
    torch.manual_seed(seed)
    model=Pulse(b,mode).to(device)
    for m in model.enc.modules():
        if isinstance(m,hc.GraphConvolution):m.forward=MethodType(graph_layer,m)
    return model
@torch.no_grad()
def predict(m,b,iv='real'):
    m.eval()
    U,E,_,R=m.embedding(b,iv)
    ws=[];qs=[];ranks=[]
    for ids in torch.arange(len(b.x),device=device).split(512):
        w,q=m.represent(b,ids,U,E,iv)
        ws.append(w);qs.append(q)
        z=torch.bmm(b.graph[ids].float(),w[:,:,None]).squeeze(-1)+torch.bmm(R[b.c[ids]],q[:,:,None]).squeeze(-1)
        c=b.c[ids]
        rank=1+((z>z[:,:1])|((z==z[:,:1])&(c<c[:,:1]))).sum(1)
        ranks.append(rank)
    return torch.cat(ranks).cpu().numpy(),torch.cat(ws),torch.cat(qs),R
def locations(mode,seed):
    return result/f'{mode}{seed}'
def fit_all(data,mode,seed):
    path=locations(mode,seed);path.mkdir(exist_ok=True,parents=True)
    if (path/'valid.json').exists():return
    start=time.time()
    clients=[init(b[0],mode,seed) for b in data]
    group=[{k:v for k,v in m.named_parameters() if k.startswith(shared)} for m in clients]
    for k,v in group[0].items():
        for r in group[1:]:r[k].data.copy_(v.data)
    optim=[torch.optim.Adam(m.parameters(),lr=.003,foreach=False) for m in clients]
    sync=mode in ['fedRate','pulse','mismatch','linked','trunk','linkSwap']
    best=-1;history=[]
    torch.cuda.reset_peak_memory_stats()
    for ep in range(1,13):
        for j in (0,1):
            for opt in optim:opt.zero_grad(set_to_none=True)
            for m,b in zip(clients,data):backward(m,b[j])
            if sync:
                for k in group[0]:
                    if mode in ('linked','trunk','linkSwap') and not k.startswith(('token.','node.')):continue
                    if group[0][k].grad is None:continue
                    avg=torch.stack([p[k].grad for p in group]).mean(0)
                    for p in group:p[k].grad.copy_(avg)
            for m,opt in zip(clients,optim):
                nn.utils.clip_grad_value_(m.parameters(),2.)
                opt.step()
        stat=np.stack([metrics(predict(m,b[2])[0]).mean(0) for m,b in zip(clients,data)])
        val=stat.mean(0)[0];history.append(stat.tolist())
        if val>best:
            best=val;at=ep
            for d,m in zip(names,clients):torch.save(m.state_dict(),path/(d+'.pt'))
        print(mode,seed,ep,round(val,4),round(time.time()-start,1),'sec',int(torch.cuda.max_memory_allocated()/1e6),'MB',flush=True)
        if ep-at>=3:break
    log=dict(mode=mode,seed=seed,at=at,history=history,seconds=time.time()-start,mb=torch.cuda.max_memory_allocated()/1e6)
    (path/'valid.json').write_text(json.dumps(log))
if __name__=='__main__':
    data=[[panel(d,j) for j in (1,2,3)] for d in names]
    print('loaded',int(torch.cuda.memory_allocated()/1e6),flush=True)
    for seed in map(int,sys.argv[1].split(',')):
        for mode in sys.argv[2:]:
            fit_all(data,mode,seed)
            gc.collect()
