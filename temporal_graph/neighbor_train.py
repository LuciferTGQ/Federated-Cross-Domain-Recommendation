"""Sequence-state transfer with residual calibration anchored to a train-only local predictor."""
import wide_train as wide
from wide_train import *
from neighbor_data import bank,basis,metadata,panel_q,folder
def setup(d,j,pre=None):
    b=wide.panel(d,j,pre) if d in names else prepare_panel(d,j,pre)
    b.init=basis(d).tolist()
    tag='expanded' if d in names else 'douban'
    b.alpha=json.loads((export/(tag+'_neighbor_fit.json')).read_text())[d]['alpha']
    for k in ('real','wrong'):
        with np.load(bank/f'{d}{j}'/(k+'.signals.npz')) as f:
            setattr(b,k,tuple(torch.tensor(f[q],device=device) for q in ('past','val')))
    if d not in names:
        if j<3:b.graph=torch.cat((b.readout,b.calendar),2)
        else:
            b.graph=torch.cat([v.gather(1,b.c[:,:,None].expand(-1,-1,v.shape[2])) for v in (b.readout,b.calendar)],2)
        del b.readout,b.calendar
    return b
class Neighbor(Pulse):
    def __init__(self,b,mode):
        super().__init__(b,mode)
        self.alpha=b.alpha
        self.scale.requires_grad_(False)
        self.trust=nn.Linear(64,1)
        nn.init.zeros_(self.trust.weight)
        nn.init.zeros_(self.trust.bias)
    def coefficients(self,b,ids,U,E,iv='real'):
        x=b.x[ids];pos=b.pos[ids];row=torch.arange(len(x),device=device)
        tok=F.embedding(x,F.pad(E,(0,0,0,1)))
        use=self.mode!='anchor' and iv not in ('cut','scoreOnly')
        evidence=(b.wrong if iv=='wrong' else b.real)[0][ids]
        if use:
            # Center evidence inside the visible history. Preserve total token weight per account.
            residual=(evidence-evidence.sum(1,keepdim=True)/(pos+1)[:,None]).tanh()
            mult=(1+.5*residual)*(x<b.n)
            mult=mult*(pos+1)[:,None]/mult.sum(1,keepdim=True)
            tok=tok*mult[:,:,None]
        init=self.local(b.local[ids]).tanh()
        y=self.seq(tok,init[None])[0][row,pos]
        h=(y+tok.sum(1)/(pos+1)[:,None]+.25*U[b.ix[ids]]+.5*init).tanh()
        # Bound shifts of local readout and selectively shrink or amplify neighbor evidence.
        weight=self.scale+.06*self.read(h).tanh()
        adjust=.05*(self.match(h)+self.baseRate.weight).tanh()
        effect=self.alpha*(1+.5*self.trust(h).tanh())
        if self.mode!='neighbor' or iv in ('cut','stateOnly'):effect=effect*0.
        if iv=='plus':effect=effect*0.+self.alpha
        return weight,adjust,effect
    def run(self,b,ids,U,E,R,training,iv='real'):
        w,q,e=self.coefficients(b,ids,U,E,iv)
        v=torch.bmm(b.graph[ids].float(),w[:,:,None]).squeeze(-1)+torch.bmm(R[b.c[ids]],q[:,:,None]).squeeze(-1)
        v=v+e*(b.wrong if iv=='wrong' else b.real)[1][ids]
        if training:return F.cross_entropy(v,torch.zeros(len(v),device=device,dtype=torch.long))
        return v
def start_model(b,mode,seed):
    torch.manual_seed(seed)
    model=Neighbor(b,mode).to(device)
    if b.domain in names:
        for m in model.enc.modules():
            if isinstance(m,hc.GraphConvolution):m.forward=MethodType(graph_layer,m)
    return model
@torch.no_grad()
def valid(m,b):
    m.eval()
    u,e,_,r=m.embedding(b)
    ranks=[]
    for ids in torch.arange(len(b.x),device=device).split(512):
        z=m.run(b,ids,u,e,r,False)
        c=b.c[ids]
        rank=1+((z>z[:,:1])|((z==z[:,:1])&(c<c[:,:1]))).sum(1)
        ranks.append(rank)
    return metrics(torch.cat(ranks).cpu().numpy()).mean(0)
def train(data,mode,seed,tag,factory=start_model):
    path=bank/tag/f'{mode}{seed}';path.mkdir(parents=True,exist_ok=True)
    if (path/'valid.json').exists():return
    start=time.time()
    clients=[factory(b[0],mode,seed) for b in data]
    optim=[torch.optim.Adam(m.parameters(),lr=.003,foreach=False) for m in clients]
    best=-1;history=[]
    torch.cuda.reset_peak_memory_stats()
    for ep in range(1,13):
        for j in (0,1):
            for opt,m,b in zip(optim,clients,data):
                opt.zero_grad(set_to_none=True)
                backward(m,b[j])
                nn.utils.clip_grad_value_(m.parameters(),2.)
                opt.step()
        scores=np.stack([valid(m,b[2]) for m,b in zip(clients,data)])
        val=scores[:,0].mean();history.append(scores.tolist())
        if val>best:
            best=val;at=ep
            for m,b in zip(clients,data):torch.save(m.state_dict(),path/(b[0].domain+'.pt'))
        if ep-at>=3:break
    log=dict(mode=mode,seed=seed,at=at,history=history,seconds=time.time()-start,mb=torch.cuda.max_memory_allocated()/1e6)
    (path/'valid.json').write_text(json.dumps(log))
    print(tag,mode,seed,at,round(best,4),round(log['seconds'],1),'sec',round(log['mb']),'MB',flush=True)
if __name__=='__main__':
    for tag,domains in [('douban',dom),('expanded',names)]:
        if tag not in sys.argv:continue
        data=[[setup(d,j) for j in (1,2,3)] for d in domains]
        for seed in seeds:
            for mode in ['anchor','neighbor','context']:
                train(data,mode,seed,tag)
                gc.collect()
        del data;gc.collect();torch.cuda.empty_cache()
