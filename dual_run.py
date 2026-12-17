"""Paired dual-domain reconstruction. Pack star edges to avoid padding to the longest book history."""
import time,sys,json,torch,numpy as np
from pathlib import Path
from graph_target import parameters,measure,forward,metrics
from torch.nn import functional as F
torch.set_num_threads(3)
device='cpu'
names=['Books','CDs_and_Vinyl']
def arr(x):return torch.as_tensor(x,dtype=torch.long,device=device)

class Data:
    def __init__(self,d):
        a=np.load('private/dual/'+d+'.npz')
        self.val=arr(a['valid'])
        self.test=arr(a['test'])
        self.m=int(a['m'])
        self.n=len(self.val)
        u,i=a['train'].T
        self.pos=np.split(i,np.flatnonzero(np.diff(u))+1)
        self.block=[]
        for row,v,t in zip(self.pos,a['valid'],a['test']):
            known=np.sort(np.r_[row,v[0],t[0]])
            self.block.append(known-np.arange(len(known)))
    def sample(self,rng):
        neg=[]
        for p,b in zip(self.pos,self.block):
            x=rng.choice(self.m-len(b),size=len(p)*4,replace=False)
            neg.append(x+np.searchsorted(b,x,side='right'))
        return neg

def pool(x,user,a):
    key=(x*a[user,:x.size(-1),0]).sum(-1)
    top=key.new_full((len(a),),-torch.inf).scatter_reduce_(0,user,key.detach(),'amax')
    w=(key-top[user]).exp()
    w=w/w.new_zeros(len(a)).index_add_(0,user,w)[user]
    return x.new_zeros((len(a),x.size(1))).index_add_(0,user,x*w[:,None]),key

def star(u,v,who,p,src,project):
    n=len(u)
    own=torch.arange(n,device=u.device)
    ids=torch.cat([own,who])
    c,k=pool(torch.cat([u,v]),ids,p[0])
    leaf=u[who]+(v-u[who])*(k[n:]-k[:n][who]).sigmoid()[:,None]
    xs=[c,leaf]
    aux=0.
    if src is not None:
        z=src
        if project:
            z=z.unsqueeze(-1)
            for w,b in zip(p[2::2],p[3::2]):z=(w@z+b.unsqueeze(-1)).tanh()
            z=z.squeeze(-1)
        w=(F.cosine_similarity(c[:,None],z,dim=-1).detach()+1)/2
        ref=(w[:,:,None]*z).sum(1)/w.sum(1,keepdim=True).clamp_min(1e-8)
        aux=.005*((c-ref).square().sum(-1)+(z-c[:,None]).square().mean(-1).sum(1))
        xs.append(z.flatten(0,1))
        ids=torch.cat((ids,own.repeat_interleave(z.size(1))))
    return pool(torch.cat(xs),ids,p[1])[0],c,aux

def check():
    torch.manual_seed(42)
    p=[x.unsqueeze(0).expand(3,*x.shape).clone() for x in parameters(8,2,device)]
    u,v,z=torch.randn(3,8,requires_grad=True),torch.randn(3,5,8,requires_grad=True),torch.randn(3,2,8)
    mask=torch.arange(5)[None]<torch.tensor([2,4,5])[:,None]
    a=forward(u,v,mask,p,z)
    b=star(u,v[mask],mask.nonzero()[:,0],p,z,True)
    grad=lambda y:torch.autograd.grad(y[0].sum()+y[2].sum(),(u,v))
    err=max((l-r).abs().max().item() for l,r in zip(a+grad(a),b+grad(b)))
    assert err<1e-5
    return err

def step(data,state,idx,neg,stage,src):
    U,V,H,K,*shared=state
    count=np.array([len(data.pos[i]) for i in idx])
    who=arr(np.repeat(np.arange(len(idx)),count))
    ids=arr(np.concatenate([data.pos[i] for i in idx]+[neg[i] for i in idx]))
    allusers=torch.cat([who,who.repeat_interleave(4)])
    users=arr(idx)
    y=U.new_zeros(len(ids));y[:len(who)]=1
    v=V[ids].requires_grad_()
    u=U[users].requires_grad_()
    p=[x.expand(len(idx),*x.shape).clone().requires_grad_() for x in shared[:8 if stage=='source' else 2]]
    z=None if src is None else src[users]
    opt=torch.optim.Adam([u,v]+p,lr=.01,foreach=True)
    scale=(5*arr(count)[allusers]).float().reciprocal()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        h,extra=u,0.
        if stage!='mf':
            h,_,aux=star(u,v[:len(who)],who,p,z,stage=='source')
            if z is not None:extra=aux.sum()
        loss=F.binary_cross_entropy_with_logits((h[allusers]*v).sum(-1),y,weight=scale,reduction='sum')+extra
        loss.backward()
        opt.step()
    with torch.no_grad():
        U[users]=u
        if stage!='mf':
            H[users],K[users],_=star(u,v[:len(who)],who,p,z,False)
            weights=arr(count).float()/count.sum()
            for x,l in zip(shared,p):x.copy_(torch.tensordot(weights,l,dims=1))
        unique,inv,freq=ids.unique(return_inverse=True,return_counts=True)
        updates=V.new_zeros(len(unique),8).index_add_(0,inv,v-V[ids])
        V[unique]+=updates/freq[:,None]

def fit(data,state,stage,src,seed,log):
    rng=np.random.default_rng(seed)
    start=time.time();best=(-1,-1);trace=[]
    for i in range(1,101 if stage=='mf' else 61):
        neg=data.sample(rng)
        order=rng.permutation(data.n)
        for s in range(0,len(order),256):step(data,state,order[s:s+256],neg,stage,src)
        val=metrics(measure(state,data.val,stage))
        trace.append(val)
        if tuple(val[1:3])>best:
            best=tuple(val[1:3]);sel=i;chosen=[x.clone() for x in state]
        if i-sel>=8:break
    log.update(selected=sel,valid=trace,seconds=time.time()-start)
    print(stage,sel,i,round(time.time()-start,2),best,flush=True)
    return chosen

def run(seed,data):
    path=Path('private/dual')/str(seed)
    path.mkdir(exist_ok=False)
    result=dict(seed=seed,check=check(),pre={},targets={})
    torch.manual_seed(seed)
    base=[]
    for j,(d,dom) in enumerate(zip(names,data)):
        U=torch.rand(dom.n,8,device=device)
        state=[U,torch.rand(dom.m,8,device=device),torch.zeros_like(U),torch.zeros_like(U)]+parameters(8,2,device)
        base.append(fit(dom,state,'gat',None,seed+j,result['pre'].setdefault(d,{})))
    for j,(d,dom) in enumerate(zip(names,data)):
        src=torch.stack([q[3] for q in base],1)
        src=src/src.norm(dim=-1,keepdim=True).clamp_min(1)
        src[:,j]=0
        for mode in ['single','source','unmapped']:
            info=result['targets'].setdefault(d,{}).setdefault(mode,dict(gat={},mf={}))
            state=fit(dom,[x.clone() for x in base[j]],mode,None if mode=='single' else src,seed+2,info['gat'])
            state[0]=state[2].clone()
            final=fit(dom,state,'mf',None,seed+3,info['mf'])
            torch.save(final[:2],path/(d+mode+'.pt'))
            ranks=measure(final,dom.test,'mf')
            np.save(path/(d+mode+'.npy'),ranks)
            info['test']=metrics(ranks)
            print(d,mode,info['test'],flush=True)
            (path/'partial.json').write_text(json.dumps(result,indent=2))
    Path(f'comparison/dual-{seed}.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    data=list(map(Data,names))
    for seed in sys.argv[1:]:run(int(seed),data)
