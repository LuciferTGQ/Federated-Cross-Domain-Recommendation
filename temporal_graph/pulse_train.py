"""Causal GRU over HCDR and directed item rates. Federate a small rate network only."""
from flow_train import *
import copy
def prepare_panel(d,j,frame=None):
    b=load(d,j,frame)
    p=flow/f'{d}{j}'
    b.traces=torch.from_numpy(np.load(p/'traces.npy'))
    b.calendar=np.load(p/'time.npy',mmap_mode='r')
    for k,v in np.load(p/'rhythm.npz').items():setattr(b,k,torch.tensor(v))
    return on_device(b)
def data_for(d):
    p=[prepare_panel(d,j) for j in [1,2,3]]
    p.append(prepare_panel(d,4,p[2].frame))
    return p
class Pulse(hc.SeqHCDR):
    def __init__(self,b,mode):
        super().__init__(SimpleNamespace(gids=range(b.users),n=b.n),'seqMix')
        self.mode=mode
        self.scale=nn.Parameter(torch.tensor(b.init if hasattr(b,'init') else json.loads((export/'calendar.json').read_text())[b.domain]))
        self.node=nn.Sequential(nn.Linear(30,32),nn.SiLU(),nn.Linear(32,16),nn.Tanh())
        self.baseRate=nn.Linear(16,1,bias=False)
        self.token=nn.Linear(16,64,bias=False)
        self.source=nn.Linear(6,64,bias=False)
        self.local=nn.Linear(6,64,bias=False)
        self.match=nn.Linear(64,16)
        self.read=nn.Linear(64,9)
        for m in [self.match,self.read,self.baseRate]:
            nn.init.zeros_(m.weight)
            if m.bias is not None:nn.init.zeros_(m.bias)
        self.noID=mode=='kernel'
        self.direct=mode not in ['flat','kernel']
        self.cross=mode in ['pulse','mismatch','individual','queryOnly','linked','linkSwap']
    def embedding(self,b,iv='real'):
        t=b.traces
        out_f=torch.sparse.mm(b.f[0],t)
        in_f=torch.sparse.mm(b.b[0],t)
        if iv=='reverse':out_f,in_f=in_f,out_f
        if not self.direct or iv=='sym':in_f=out_f=(out_f+in_f)*.5
        rate=self.node(torch.cat([t,out_f,in_f],1))
        if self.noID:
            return torch.zeros(len(b.frame[3]),64,device=device,requires_grad=True),self.token(rate),None,rate
        u,e,aux=self.encode(b.frame)
        if iv=='noID':u=u*0;e=e*0
        # Joint outgoing message: the SAME ordered operator acts on learned HCDR embeddings.
        Fwd,Back=(b.b,b.f) if iv=='reverse' else (b.f,b.b)
        a=hc.Propagate.apply(e,Fwd)
        v=hc.Propagate.apply(e,Back)
        if not self.direct or iv=='sym':a=v=(a+v)*.5
        encoded=e+.25*(a-v)+self.token(rate)
        return u,encoded,aux,rate
    def represent(self,b,ids,U,E,iv='real'):
        x=b.x[ids];pos=b.pos[ids];row=torch.arange(len(x),device=device)
        tok=F.embedding(x,F.pad(E,(0,0,0,1)))
        start=self.local(b.local[ids])
        if self.cross and iv!='cut':
            extra=(b.shuffled if iv=='wrong' or self.mode in ('mismatch','linkSwap') else b.extra)[ids]
            start=start+self.source(extra)
        init=torch.tanh(start)
        y=self.seq(tok,init[None])[0][row,pos]
        h=torch.tanh(y+tok.sum(1)/(pos+1)[:,None]+.25*U[b.ix[ids]]+.5*init)

        w=self.scale+.25*torch.tanh(self.read(h))

        # Factorized full-catalog preference, no table of independent item biases.
        query=self.match(h)*.25+self.baseRate.weight
        return w,query
    def run(self,b,ids,U,E,R,training,iv='real'):
        x=b.x[ids]
        w,query=self.represent(b,ids,U,E,iv)
        g=b.graph[ids].float() if hasattr(b,'graph') else torch.cat([take(b.readout,ids),take(b.calendar,ids)],2)
        score=torch.bmm(g,w[:,:,None]).squeeze(-1)
        if training:
            score=score+torch.bmm(R[b.c[ids]],query[:,:,None]).squeeze(-1)
            return F.cross_entropy(score,torch.zeros(len(x),device=device,dtype=torch.long))
        score=score+query@R.T
        i,t=torch.where(x<b.n)
        score[i,x[i,t]]=-torch.inf
        return score
def backward(m,b):
    m.train()
    U,E,aux,R=m.embedding(b)
    u,e,r=[q.detach().requires_grad_() for q in (U,E,R)]
    for ids in torch.arange(len(b.x),device=device).split(512):
        l=m.run(b,ids,u,e,r,True)
        (l*len(ids)/len(b.x)).backward()
    outs=[U,E];g=[u.grad,e.grad]
    # Only models scoring directly with R have this additional gradient path.
    if r.grad is not None:outs.append(R);g.append(r.grad)
    if aux is not None:
        outs.append(m.aux(b.ix,None,b.frame,(U,E,aux)))
        g.append(torch.tensor(.02,device=device))
    torch.autograd.backward(outs,g)
@torch.no_grad()
def assess(m,b,iv='real'):
    m.eval()
    u,e,_,r=m.embedding(b,iv)
    out=[]
    for ids in torch.arange(len(b.x),device=device).split(256):
        s=m.run(b,ids,u,e,r,False,iv)
        v=s.gather(1,b.c[ids])
        out.append(torch.stack([1+(a>v[:,:1]).sum(1) for a in (v[:,1:],s)]))
    ranks=torch.cat(out,1).cpu().numpy()
    return ranks,metrics(ranks).mean(1)
shared=('node.','baseRate.','token.','match.','read.','local.','source.','seq.')
def train_all(panels,mode,seed):
    paths=[flow/d/f'{mode}{seed}' for d in dom]
    if all((p/'done.json').exists() for p in paths):return
    start=time.time()
    clients=[]
    for b,p in zip(panels,paths):
        p.mkdir(exist_ok=True,parents=True)
        torch.manual_seed(seed)
        m=Pulse(b[0],mode).to(device)
        clients.append(m)
    group=[{k:v for k,v in m.named_parameters() if k.startswith(shared)} for m in clients]
    for k,v in group[0].items():
        for r in group[1:]:r[k].data.copy_(v.data)
    sync=mode in ['fedRate','pulse','mismatch','linked','trunk','linkSwap']
    optim=[torch.optim.Adam(m.parameters(),lr=.003) for m in clients]
    best=-1;history=[]
    for ep in range(1,17):
        for j in (0,1):
            for m,opt,b in zip(clients,optim,panels):
                opt.zero_grad(set_to_none=True)
                backward(m,b[j])
            if sync:
                for k in group[0]:
                    if mode in ('linked','trunk','linkSwap') and not k.startswith(('token.','node.')):continue
                    if group[0][k].grad is None:continue
                    avg=torch.stack([p[k].grad for p in group]).mean(0)
                    for p in group:p[k].grad.copy_(avg)
            for m,opt in zip(clients,optim):
                # Coordinate clipping preserves shared optimizer trajectories.
                nn.utils.clip_grad_value_(m.parameters(),2.)
                opt.step()
        scores=np.stack([assess(m,b[2])[1] for m,b in zip(clients,panels)])
        val=scores[:,1,0].mean()
        history.append(scores)
        if val>best:
            for p,m in zip(paths,clients):torch.save(m.state_dict(),p/'best.pt')
            best=val;at=ep
        if ep-at>=4:break
    avg=[]
    for i,(p,m,b) in enumerate(zip(paths,clients,panels)):
        m.load_state_dict(torch.load(p/'best.pt',map_location='cpu',weights_only=True))
        rec=dict(method=mode,seed=seed,epoch=at,domain=dom[i],valid=np.stack(history)[:,i].tolist(),shared=sum(t.numel() for k,t in group[0].items() if mode not in ('linked','trunk','linkSwap') or k.startswith(('token.','node.'))) if sync else 0)
        ivs=['real']+(['noID','sym','reverse'] if m.direct else [])+(['cut','wrong'] if m.cross else [])
        for iv in ivs:
            r,s=assess(m,b[3],iv)
            rec[iv]=s.tolist()
            np.save(p/(iv+'.npy'),r)
        avg.append(rec['real'])
        rec['elapsedAll']=time.time()-start
        (p/'done.json').write_text(json.dumps(rec))
    print(mode,seed,at,round(best,4),np.round(np.mean(avg,0)[:,0],4),round(time.time()-start,1),flush=True)
if __name__=='__main__':
    datasets=[data_for(d) for d in dom]
    for seed in map(int,sys.argv[1].split(',')):
        for mode in sys.argv[2:]:train_all(datasets,mode,seed)
