"""Differentiable directed item messages before the GRU. No old neural checkpoints."""
from flow_data import *
import hcdr_seq as hc
from hcdr_seq import torch,nn,F,SimpleNamespace
torch.set_num_threads(2)
gpu=os.environ.get('FLOW_DEVICE','cpu')=='cuda'
hc.args.cuda=gpu
device=torch.device('cuda' if gpu else 'cpu')
def on_device(b):
    if not gpu:return b
    def send(t):
        if torch.is_tensor(t):return t.cuda()
        if isinstance(t,tuple):return tuple(send(v) for v in t)
        if isinstance(t,np.memmap):
            target=torch.empty(t.shape,dtype=torch.float16,device='cuda')
            for i in range(0,len(t),128):target[i:i+128].copy_(torch.tensor(t[i:i+128]))
            return target
        return t
    for k,v in vars(b).items():setattr(b,k,send(v))
    return b
def take(z,ids):
    return z[ids].float() if torch.is_tensor(z) else torch.tensor(z[ids.numpy()],dtype=torch.float)
def sparse(x):
    x=x.tocsr().astype('f')
    return torch.sparse_csr_tensor(x.indptr,x.indices,x.data,size=x.shape)
def compact(a):
    x=sp.csr_matrix((a.values().numpy(),a.col_indices().numpy(),a.crow_indices().numpy()),shape=a.shape)
    if x.nnz>64*x.shape[0]:
        a=sparse(shrink(x.copy(),64))
    return (a,a.transpose(0,1).to_sparse_csr())
def load(d,j,frame=None):
    p=flow/f'{d}{j}'
    q=SimpleNamespace(**json.loads((p/'info.json').read_text()))
    for key,v in np.load(p/'panel.npz').items():setattr(q,key,torch.tensor(v,dtype=torch.long))
    for key,v in np.load(p/'message.npz').items():setattr(q,key,torch.tensor(v))
    q.readout=np.load(p/'readout.npy',mmap_mode='r')
    def directed(k):
        x=sp.load_npz(p/(k+'.npz'))
        return sparse(x),sparse(x.T)
    q.f=directed('f');q.b=directed('b')
    if frame is None:
        a,v,r,mask=torch.load(base/'sorted_graph'/f'{d}{min(j,3)}.pt',weights_only=True,map_location='cpu',mmap=True)
        a,v=compact(a),compact(v)
        aug=None
        if j<3:
            z=a[0]
            vals=z.values()*(torch.rand(z.values().shape,generator=torch.Generator().manual_seed(42+j))>=.05)
            sub=torch.sparse_csr_tensor(z.crow_indices(),z.col_indices(),vals,size=z.shape)
            aug=(sub,sub.transpose(0,1).to_sparse_csr())
        frame=(a,v,r,mask,aug)
    q.frame=frame
    q.swap=q.v.clone()
    for k in range(2):
        for n in torch.unique(q.length[:,k]):
            ii=torch.where(q.length[:,k]==n)[0]
            q.swap[ii,k]=q.v[ii.roll(1),k]
    return q
class Flow(hc.SeqHCDR):
    def __init__(self,b,kind):
        super().__init__(SimpleNamespace(gids=range(b.users),n=b.n),'seqMix')
        self.mode=kind
        self.flow=nn.Linear(64,64,bias=False)
        self.combine=nn.Linear(128,64)
        self.inject=nn.Linear(128,64,bias=False)
        self.reliability=nn.Linear(64,2)
        self.edge=nn.Linear(64,5)
        for m in (self.edge,self.reliability):
            nn.init.zeros_(m.weight);nn.init.zeros_(m.bias)
        self.scale=nn.Parameter(torch.tensor(weights(b.domain)[[0,2,3,4,5]]))
        self.coeff=torch.tensor(json.loads(Path('temporal_graph/routing',corp+'_pathgate.json').read_text())[b.domain]['profile'],device=device)
        self.temp=nn.Parameter(torch.tensor(.5))
    def embedding(self,b,flip=False):
        u,e,aux=self.encode(b.frame)
        if self.mode!='read':
            z=self.flow(e)
            f=hc.Propagate.apply(z,b.f)
            r=hc.Propagate.apply(z,b.b)
            if flip:f,r=r,f
            if self.mode=='sym':f=r=.5*(f+r)
            update=self.combine(torch.cat((F.layer_norm(f,(64,)),F.layer_norm(r,(64,))),1))
            e=e+.2*torch.tanh(update)
        return u,e,aux
    def run(self,b,ids,U,E,train=False,iv='real'):
        x=b.x[ids];user=b.ix[ids]
        row=torch.arange(len(x),device=device)
        pos=b.pos[ids]
        use=self.mode in ('state','wrong','fuse','wrongFuse','head')
        v=b.swap[ids] if iv=='wrong' or self.mode.startswith('wrong') else b.v[ids]
        if iv=='cut':v=torch.zeros_like(v)
        tok=F.embedding(x,F.pad(E,(0,0,0,1)))
        tok=F.dropout(tok,.2,self.training)
        if use and self.mode!='head':
            # Per-step matching uses prototypes of earlier observed items only.
            ph=F.pad(b.proto,(0,0,0,0,0,1))[x]
            relation=8*v[:,None]*ph
            msg=self.inject(relation.flatten(2))
            tok=tok+.25*torch.tanh(msg)
        h=tok.sum(1)/(pos+1)[:,None]+self.mix_logit.sigmoid()*self.seq(tok)[0][row,pos]+.25*U[user]
        if train:
            cand=b.c[ids]
            neural=(self.out.weight[cand]*h[:,None]).sum(-1)+self.out.bias[cand]
        else:neural=self.out(h)
        graph=take(b.readout,ids)
        theta=self.scale*(1+.5*torch.tanh(self.edge(h)))
        scores=neural*self.temp.clamp(.1,2)+torch.bmm(graph,theta[:,:,None]).squeeze(-1)
        if self.mode in ('fuse','wrongFuse','head'):
            transfer=(1+.5*torch.tanh(self.reliability(h)))*self.coeff
            for k in range(2):
                pred=v[:,k]@b.proto[:,k].T
                if train:pred=pred.gather(1,cand)
                scores=scores+8*pred*transfer[:,k:k+1]
        if train:
            y=torch.zeros(len(x),dtype=torch.long,device=device)
            return F.cross_entropy(scores,y)+.25*F.cross_entropy(neural,y)
        i,j=torch.where(x<b.n)
        scores[i,x[i,j]]=-torch.inf
        return scores
def step(m,b,opt):
    m.train();opt.zero_grad(set_to_none=True)
    U,E,aux=m.embedding(b)
    # Accumulate exact chain rule over chunks, use one graph propagation per snapshot.
    u,e=[q.detach().requires_grad_() for q in [U,E]]
    for ids in torch.randperm(len(b.x),device=device).split(256):
        loss=m.run(b,ids,u,e,True)
        (loss*(len(ids)/len(b.x))).backward()
    regular=m.aux(b.ix,None,b.frame,(U,E,aux))
    torch.autograd.backward([U,E,regular],[u.grad,e.grad,torch.tensor(.1,device=device)])
    torch.nn.utils.clip_grad_norm_(m.parameters(),5)
    opt.step()
@torch.no_grad()
def evaluate(m,b,iv='real'):
    m.eval()
    u,e,_=m.embedding(b,iv=='flip')
    ranks=[]
    for ids in torch.arange(len(b.x),device=device).split(192):
        s=m.run(b,ids,u,e,False,iv)
        vals=s.gather(1,b.c[ids])
        ranks.append(torch.stack([1+(a>vals[:,:1]).sum(1) for a in [vals[:,1:],s]]))
    r=torch.cat(ranks,1).cpu().numpy()
    return r,metrics(r).mean(1)
def fit(d,panels,kind,seed,model=Flow):
    name=flow/d/f'{kind}{seed}'
    if (name/'done.json').exists():return
    name.mkdir(exist_ok=True,parents=True)
    t=time.time();torch.manual_seed(seed)
    m=model(panels[0],kind).to(device)
    opt=torch.optim.Adam(m.parameters(),lr=.003)
    record=dict(device=str(device),seed=seed,method=kind,valid=[],domain=d)
    best=-1
    for ep in range(1,17):
        for b in panels[:2]:step(m,b,opt)
        _,a=evaluate(m,panels[2])
        record['valid'].append(a.tolist())
        if a[1,0]>best:
            best=a[1,0];at=ep
            torch.save(m.state_dict(),name/'best.pt')
        if ep==1:print(d,kind,seed,'epoch 1',np.round(a[:,0],3),round(time.time()-t,1),flush=True)
        if ep-at>=4:break
    m.load_state_dict(torch.load(name/'best.pt',map_location='cpu',weights_only=True))
    ivs=['real']
    if kind in ['flow','state','fuse']:ivs+=['flip']
    if kind in ['state','head','fuse']:ivs+=['cut','wrong']
    if hasattr(m,'interventions'):ivs=m.interventions
    for iv in ivs:
        r,a=evaluate(m,panels[3],iv)
        np.save(name/(iv+'.npy'),r)
        record[iv]=a.tolist()
    record.update(epoch=at,seconds=time.time()-t)
    (name/'done.json').write_text(json.dumps(record))
    print(d,kind,seed,at,np.round(np.array(record['real'])[:,0],4),round(time.time()-t,1),flush=True)
if __name__=='__main__':
    for d in sys.argv[1].split(','):
        panels=[load(d,j) for j in [1,2,3]]
        panels.append(load(d,4,panels[-1].frame))
        panels=[on_device(b) for b in panels]
        for seed in map(int,sys.argv[2].split(',')):
            for kind in sys.argv[3:]:fit(d,panels,kind,seed)
        del panels;gc.collect()
