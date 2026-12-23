"""Chronological routing of target hyperedges by overlap accounts. Never read future source events."""
from prefix_panel import *
import torch,sys,time
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from readout import fit,features,rank,metrics
cache=base/'route'
cache.mkdir(exist_ok=True)
export=Path('temporal_graph/routing')
export.mkdir(exist_ok=True)
seeds=[42,2026,2027] if corp=='douban' else [42]
dev='cuda'
def tensor(v,dtype=torch.float):
    return torch.as_tensor(v,dtype=dtype,device=dev)
def csr(a):
    return torch.sparse_csr_tensor(a.indptr,a.indices,a.data,size=a.shape,device=dev,dtype=torch.float)
def message(d,t,h):
    # Fit a local, normalized interaction factorization using that snapshot only.
    p=cache/f'{d}_{t}_factor.npy'
    if p.exists():return tensor(np.load(p))
    seen=h.sum(1).A1>0
    z=sp.diags(h.sum(1).A1.clip(min=1)**(-.5))@h@sp.diags(h.sum(0).A1.clip(min=1)**(-.25))
    a=csr(z.tocsr());at=csr(z.T.tocsr())
    torch.manual_seed(42)
    v=torch.randn(a.size(1),80,device=dev)
    for _ in range(4):
        q=torch.linalg.qr(a@v).Q
        v=torch.linalg.qr(at@q).Q
    u,s,_=torch.linalg.svd(a@v,full_matrices=False)
    x=u[:,1:65]*s[1:65]
    x=x-x[seen].mean(0)
    x=F.normalize(x)*tensor(seen)[:,None]
    np.save(p,x.cpu().numpy())
    return x
def lookup(d,t):
    rows=[[(i,r) for i,r in a if r<t] for a in ev[d].values()]
    x=pad_sequence([torch.tensor([i for i,r in a],dtype=torch.long) for a in rows],batch_first=True,padding_value=-1).cuda()
    return tensor(list(ev[d]),torch.long),x
def transfer(d,t,H,part,states,perm=0):
    ids,x=lookup(d,t)
    u,hist,c=queries(d,H[d],part)
    us=tensor(u,torch.long)
    seq=pad_sequence([torch.tensor(h) for h in hist],batch_first=True,padding_value=-1).cuda()
    cand=tensor(c,torch.long)
    n=H[d].shape[1]
    # Peer query and anchor slots are distinct. Only the former are permuted.
    sources=[]
    for j,s in enumerate(dom):
        if s==d:continue
        z=states[s]
        length=tensor(H[s].sum(1).A1)
        q=z.clone()
        if perm:
            g=torch.Generator(device=dev).manual_seed(1000*perm+j)
            for k in range(1,17):
                ii=ids[length[ids]==k]
                if len(ii):q[ii]=z[ii[torch.randperm(len(ii),device=dev,generator=g)]]
        sources.append((q[us],z[ids],length[us]>0))
    reverse=torch.full((len(idmap),),-1,dtype=torch.long,device=dev)
    reverse[ids]=torch.arange(len(ids),device=dev)
    peers,slot=torch.where(x>=0)
    it=x[peers,slot]
    L=(x>=0).sum(1)
    deg=tensor(H[d].sum(0).A1).clamp_min(1)
    result=[]
    for i in range(0,len(us),96):
        r=slice(i,i+96)
        m=len(us[r])
        start=torch.arange(x.size(1),device=dev)
        q=torch.zeros(m,n+1,device=dev)
        q.scatter_(1,seq[r]%(n+1),1.)
        q[:,-1]=0
        # Each anchor contributes only earlier matched items to a candidate.
        count=q[:,x]
        prev=(count*deg.rsqrt()[x]).cumsum(2)
        fw=(prev-count*deg.rsqrt()[x])[:,peers,slot]
        rv=(prev[:,:,-1:]-prev)[:,peers,slot]
        del prev,count
        def reduce(z):
            return torch.zeros(m,n,device=dev).scatter_add_(1,it.expand(m,-1),z).gather(1,cand[r])
        S=sum(a[r]@b.T for a,b,_ in sources)
        S.scatter_(1,reverse[us[r]][:,None],0.)
        K=S[:,peers]*8
        # Normalize over all target peers, so absent messages contribute zero.
        def evidence(w):
            return reduce(K*w)/(reduce(w.square())+0.003).sqrt()
        def profile(Y):
            return reduce(Y[:,peers])/(deg[cand[r]]+4).sqrt()
        v=profile(S*8)
        fwd=evidence(fw)
        back=evidence(rv)
        result.append(torch.stack([v,fwd,back,*(profile(a[r]@b.T*8) for a,b,_ in sources)],dim=-1).cpu())
    return torch.cat(result).numpy(),u,np.stack([a.cpu().numpy() for _,_,a in sources],1).any(1)
def generate(parts,perm=0):
    for part in parts:
        t=cut if part=='train' else end
        H={s:matrix(s,t)[0] for s in dom}
        states={s:message(s,t,h) for s,h in H.items()}
        for d in dom:
            target=cache/f'{d}_{part}_{perm}.npz'
            if target.exists():continue
            a,u,o=transfer(d,t,H,part,states,perm)
            np.savez(target,a=a.astype('f2'),u=u,o=o)
            print(part,d,perm,a.shape,round(float(a.std()),4),flush=True)
if __name__=='__main__':
    for i in sys.argv[2:]:generate(sys.argv[1].split(','),int(i))
