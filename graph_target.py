"""Batched user-client adaptation of LafinHana/FedGCDR (09c63ef), no upstream files modified."""
import sys, json, time, argparse
from types import SimpleNamespace
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
from study_data import SCENES,path,train_matrix,candidates,metrics,rank
sys.path.insert(0,str(Path('../FedGCDR-official').resolve()))
from model.fedgcdr.model import GAT,MLP

def center(x,mask,a):
    # In the published code e_ij = query_i + key_j. The row constant cancels.
    key=(x*a[:,None,:x.size(-1),0]).sum(-1)
    w=key.masked_fill(~mask,-torch.inf).softmax(-1)
    return (x*w[:,:,None]).sum(1),key

def forward(u,v,valid,params,transfer=None,mapped=True):
    x=torch.cat([u[:,None],v],1)
    mask=F.pad(valid,(1,0),value=True)
    c,k=center(x,mask,params[0])
    # Every leaf attends to itself and the central user only.
    leaf=u[:,None]+(v-u[:,None])*(k[:,1:]-k[:,:1]).sigmoid()[:,:,None]
    nodes=torch.cat([c[:,None],leaf],1)
    aux=0.
    if transfer is not None:
        z=transfer
        if mapped:
            z=z.unsqueeze(-1)
            for w,b in zip(params[2::2],params[3::2]):
                z=(w@z+b.unsqueeze(-1)).tanh()
            z=z.squeeze(-1)
        sim=(F.cosine_similarity(c[:,None],z,dim=-1).detach()+1)/2
        ref=(sim[:,:,None]*z).sum(1)/sim.sum(1,keepdim=True).clamp_min(1e-8)
        aux=.005*((c-ref).square().sum(-1)+(z-c[:,None]).square().mean(-1).sum(1))
        nodes=torch.cat([nodes,z],1)
        mask=F.pad(mask,(0,z.size(1)),value=True)
    return center(nodes,mask,params[1])[0],c,aux

def parameters(d,k,device):
    gat=GAT(SimpleNamespace(device=device),d,d,d)
    mlps=[MLP(d).to(device) for _ in range(k)]
    return [p.detach().clone() for p in gat.parameters()]+[torch.stack([list(m.parameters())[i].detach() for m in mlps]) for i in range(6)]

def parity():
    torch.manual_seed(42)
    d=8
    gat=GAT(SimpleNamespace(device='cpu'),d,d,d)
    modules=[MLP(d) for _ in range(3)]
    params=[p.unsqueeze(0) for p in gat.parameters()]+[torch.stack([list(m.parameters())[i] for m in modules])[None] for i in range(6)]
    x=torch.randn(8,d,requires_grad=True)
    z=torch.randn(3,d)
    y,c,s,m=gat(x,True,None,[mod(t) for mod,t in zip(modules,z)])
    h,first,loss=forward(x[:1],x[None,1:],torch.ones(1,7,dtype=torch.bool),params,z[None])
    lhs=torch.autograd.grad(y[0].sum()+s+m,x)[0]
    rhs=torch.autograd.grad(h.sum()+loss.sum(),x)[0]
    errors=[(a-b).abs().max().item() for a,b in [(y[0],h[0]),(c[0],first[0]),(s+m,loss[0]),(lhs,rhs)]]
    assert max(errors)<1e-5
    return errors

class Domain:
    def __init__(self,scene,name,device):
        self.name=name
        x=train_matrix(path(scene,name))
        self.n,self.m=x.shape
        self.count=torch.tensor(np.diff(x.indptr),device=device,dtype=torch.long)
        self.width=int(self.count.max())
        pos=np.zeros((self.n,self.width),dtype=np.int64)
        for i in range(self.n):
            row=x.indices[x.indptr[i]:x.indptr[i+1]]
            pos[i,:len(row)]=row
        self.pos=torch.tensor(pos,device=device)
        self.seen=torch.tensor(x.toarray(),device=device,dtype=torch.bool)
        self.valid=torch.tensor(candidates(scene,name,'valid'),device=device)
        if scene!='FKCB':
            # Draw from the union of the same archived, full-history-filtered negative pools.
            mask=np.ones(x.shape,dtype=bool)
            rows=np.loadtxt(path(scene,name)/'train_data.txt',dtype=int)[:,0]
            mask[rows[:,None],np.load(path(scene,name)/'train_neg.npy')]=False
            self.seen=torch.tensor(mask,device=device)

def measure(state,cand,stage):
    u,v=state[:2] if stage=='mf' else (state[2],state[1])
    logits=torch.cat([(u[i:i+128,None]*v[c]).sum(-1) for i,c in zip(range(0,len(u),128),cand.split(128))])
    return rank(logits.cpu().numpy())

def step(dom,state,idx,stage,source,lr,opts):
    U,V,H,K,*shared=state
    nuser=len(idx)
    lengths=dom.count[idx]
    width=int(lengths.max())
    valid=torch.arange(width,device=U.device)[None,:]<lengths[:,None]
    neg=torch.rand((nuser,dom.m),device=U.device).masked_fill_(dom.seen[idx],-1).topk(width*4).indices
    ids=torch.cat([dom.pos[idx,:width],neg],1)
    used=torch.cat([valid,valid.repeat_interleave(4,1)],1)
    labels=torch.zeros_like(ids,dtype=U.dtype)
    labels[:,:width]=1
    params=[p.expand(nuser,*p.shape).clone().requires_grad_() for p in shared[:(8 if source is not None else 2)]]
    u=U[idx].requires_grad_()
    v=V[ids].requires_grad_()
    z=None if source is None else source[idx]
    if z is not None and opts.noise:
        noise=torch.randn_like(z)*((2*np.log(1.25/1e-5))**.5/8)
        noise[:,opts.target_idx]=0
        z=z+noise
    opt=torch.optim.Adam([u,v]+params,lr=lr,foreach=True)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        h,aux=u,0.
        if stage!='mf':
            h,_,aux=forward(u,v[:,:width],valid,params,z)
        logits=(h[:,None]*v).sum(-1)
        bce=F.binary_cross_entropy_with_logits(logits,labels,reduction='none')
        loss=((bce*used).sum(-1)/(5*lengths)+aux).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        U[idx]=u
        if stage!='mf':
            # Upstream train_gat persists a raw-source final pass. Mapped variant is explicit.
            H[idx],K[idx],_=forward(u,v[:,:width],valid,params,z,opts.mapped)
            weights=lengths.float()/lengths.sum()
            for dst,p in zip(shared,params):
                dst.copy_(torch.tensordot(weights,p,dims=1))
        flat=ids[used]
        delta=torch.zeros_like(V).index_add_(0,flat,(v[used]-V[flat]))
        denom=V.new_zeros(len(V)).index_add_(0,flat,V.new_ones(len(flat)))
        V.add_(delta/denom.clamp_min_(1)[:,None])

def fit(dom,state,stage,source,lr,opts,log):
    start=time.perf_counter()
    best=-1
    trace=[]
    for epoch in range(1,(opts.ft if stage=='mf' else opts.rounds)+1):
        for ids in torch.randperm(dom.n,device=state[0].device).split(opts.batch):
            step(dom,state,ids,stage,source,lr,opts)
        val=metrics(measure(state,dom.valid,stage))
        trace.append(val)
        if val[0]>best:
            best=val[0]
            selected=epoch
            snapshot=[x.clone() for x in state]
        if epoch-selected>=opts.patience:
            break
    key=dom.name+'-'+stage
    log[key]=dict(selected=selected,valid=trace,seconds=time.perf_counter()-start)
    print(key,selected,epoch,round(best,3),round(log[key]['seconds'],1),flush=True)
    return snapshot

def main(a):
    torch.set_num_threads(4)
    device='cuda'
    names=SCENES[a.scene]
    a.target_idx=names.index(a.target)
    out=Path('private/diagnose' if a.diagnose else 'private/graph')/a.name
    out.mkdir(parents=True,exist_ok=False)
    results=dict(config=vars(a),forward_check=parity(),history={})
    torch.manual_seed(a.seed)
    domains=[Domain(a.scene,d,device) for d in names]
    target=domains[a.target_idx]
    trained=[]
    for dom in domains:
        U=torch.rand(dom.n,a.dim,device=device)
        V=torch.rand(dom.m,a.dim,device=device)
        state=[U,V,torch.zeros_like(U),torch.zeros_like(U)]+parameters(a.dim,len(names),device)
        trained.append(fit(dom,state,'gat',None,a.lr,a,results['history']))
    src=torch.stack([s[3] for s in trained],1)
    src=src/src.norm(dim=-1,keepdim=True).clamp_min(1)
    src[:,a.target_idx]=0
    base=trained[a.target_idx]
    results['models']={}
    if a.diagnose:
        # Preserve joint structure across sources. Break only target-to-source identity.
        rng=np.random.default_rng(a.seed+701)
        order=rng.permutation(len(src))
        while np.any(order==np.arange(len(src))):
            order=rng.permutation(len(src))
        variants=dict(aligned=src,deranged=src[order],single=None)
    else:
        variants=dict(source=src,single=None)
    for mode,teacher in variants.items():
        torch.manual_seed(a.seed+1)
        state=fit(target,[x.clone() for x in base],mode,teacher,a.lr,a,results['history'])
        state[0]=state[2].clone()
        torch.manual_seed(a.seed+2)
        final=fit(target,state,'mf',None,a.mf_lr,a,results['history'][target.name+'-'+mode])
        torch.save(final[:2],out/(mode+'.pt'))
        results['models'][mode]=metrics(measure(final,target.valid,'mf'))
    results['allocated_mib']=torch.cuda.max_memory_allocated()/2**20
    (out/'validation.json').write_text(json.dumps(results,indent=2))
    if a.diagnose:
        record=Path('study/diagnose')/(a.name+'.json')
        record.parent.mkdir(exist_ok=True,parents=True)
        with record.open('x') as f:json.dump(results,f,indent=2)
    print(results['models'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('scene')
    p.add_argument('target')
    p.add_argument('name')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--lr',type=float,default=.01)
    p.add_argument('--mf-lr',type=float,default=.01)
    p.add_argument('--dim',type=int,default=8)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--rounds',type=int,default=60)
    p.add_argument('--ft',type=int,default=100)
    p.add_argument('--patience',type=int,default=8)
    p.add_argument('--noise',action='store_true')
    p.add_argument('--diagnose',action='store_true')
    p.add_argument('--mapped',action='store_true')
    main(p.parse_args())
