"""Temporal adaptation of one-layer FedHCDR filters. No cached future interactions."""
from sequence import *
from graph import data_all,incidence,operator,END,dayfile
from models.hl_filter.gcn import GraphConvolution
from types import SimpleNamespace
# Snapshot intervals chosen once, all domains share these boundaries.
cuts=([0,3*86400,6*86400,9*86400,12*86400,15*86400,18*86400,END] if shop else [0]+[int(np.datetime64(str(y)+'-01-01').astype(int)) for y in range(2009,2015)])
def gpu(a):return torch.as_tensor(a,device='cuda')
def unit(x):return F.normalize(x,dim=-1)
def design(d,ds,uid,graph,model):
    # Node inputs are detached parameters of the training-only sequence model.
    # Only preceding tokens and edges enter a training example's context.
    v=torch.cat([unit(model.emb.weight[:-1]),unit(model.head.weight)],1)/2**.5
    vn=v.cpu().numpy()
    n=len(vn)
    x,y,_=ds['train']
    tt=json.loads((root/d/dayfile).read_bytes())
    dates=np.array([t for row in tt for t in row[1:] if t<END])
    assert len(dates)==int(y.ge(0).sum())
    uidx=np.array([uid[r[0]] for r in records(d,'train')])
    def contexts(x,y,users,train):
        valid=y>=0
        if not train:valid=torch.arange(x.size(1),device='cuda')[None,:]==valid.sum(1,keepdim=True)-1
        history=unit(F.pad(v,(0,0,0,1))[x].cumsum(1)[valid])
        return gpu(users)[torch.where(valid)[0]],history,model.features(x)[valid],y[valid]
    alltrain=contexts(x,y,uidx,True)
    train=[]
    # Use local row indices only for the user hypergraph, preventing isolated user overhead.
    for lo,hi in zip(cuts,cuts[1:]+[END+1]):
        h=incidence(graph,lo)
        active=np.flatnonzero(np.diff(h.indptr))
        if len(active)>0:
            b=h[active].tocsr()
            u0=b@vn
            u0/=np.maximum(np.linalg.norm(u0,axis=1,keepdims=True),1e-8)
            au=np.zeros((h.shape[0],128),'f')
            au[active]=operator(b)@u0
            av=operator(b.T.tocsr())@vn
            au=gpu(au); av=gpu(av)
        else:au=torch.zeros(graph[1],128,device='cuda');av=torch.zeros_like(v)
        if lo==END:break
        ix=gpu(np.flatnonzero((dates>=lo)&(dates<hi)))
        if not len(ix):continue
        u,q,r,y0=[z[ix] for z in alltrain]
        train.append((q,au[u],r,y0,v,av))
    evals={}
    for label in ['valid','test']:
        x,y,c=ds[label]
        us=np.array([uid[r[0]] for r in records(d,label)])
        u,q,r,_=contexts(x,y,us,False)
        evals[label]=(q,au[u],r,c,v,av)
    return train,evals
class Pair(nn.Module):
    def __init__(self,graph=True):
        super().__init__()
        args=SimpleNamespace(cuda=True,gpu=0)
        self.graph=graph
        for name in ('ulo','uhi','vlo','vhi'):
            setattr(self,name,GraphConvolution(128,128,args,mode='low' if name.endswith('lo') else 'high'))
    def apply_filter(self,layer,x,ax):
        # A(XW)=(AX)W for fixed input, equivalent to upstream one-layer
        # residual with no dropout, using latest snapshot for neighbor messages.
        sign=1 if layer.mode=='low' else -1
        z=(1+sign*layer.beta)*x
        if self.graph:z=z+sign*ax
        return unit((x+z@layer.weight+layer.bias)*.5)
    def forward(self,x,ax,v,av):
        f=self.apply_filter
        return 4*(f(self.ulo,x,ax)@f(self.vlo,v,av).T+f(self.uhi,x,ax)@f(self.vhi,v,av).T)

@torch.no_grad()
def scores(hs,cache,models,part):
    outvals=[]
    for h,(_,ev),m in zip(hs,cache,models):
        q,aq,r,c,v,av=ev[part]
        z=m.head(r)+h(q,aq,v,av)
        outvals.append(z.gather(1,c).cpu().numpy())
    return outvals

def train(seed,kind,models,cache,start):
    dest=out/(kind+str(seed))
    if (dest/'done.json').exists():return
    dest.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    hs=[Pair(kind!='noedge').cuda() for d in dom]
    for h in hs[1:]:h.ulo.load_state_dict(hs[0].ulo.state_dict())
    opt=[torch.optim.AdamW(h.parameters(),lr=.002) for h in hs]
    w=np.array([sum(len(q[0]) for q in tr) for tr,_ in cache])
    best=-1
    hist=[]
    for rnd in range(1,16):
        for h,m,op,(tr,_) in zip(hs,models,opt,cache):
            batches=[]
            for k,pack in enumerate(tr):
                for ix in torch.randperm(len(pack[0]),device='cuda').split(3072):
                    batches.append((k,ix))
            for step in torch.randperm(len(batches)).tolist():
                k,ix=batches[step]
                q,aq,r,y,v,av=tr[k]
                op.zero_grad(set_to_none=True)
                logit=m.head(r[ix])+h(q[ix],aq[ix],v,av)
                F.cross_entropy(logit,y[ix]).backward()
                op.step()
        if kind not in ('personal','isolated'):exchange(hs,w/w.sum(),('ulo.',))
        vals=np.array([stats(x) for x in scores(hs,cache,models,'valid')])
        z=vals.mean(0)[0];hist.append(vals.tolist())
        print(kind,seed,rnd,'v',round(z,4),round(time.time()-start,2),flush=True)
        if z>best:
            best=z;at=rnd
            torch.save([h.state_dict() for h in hs],dest/'best.pt')
        elif rnd-at>=4:break
    for h,w0 in zip(hs,torch.load(dest/'best.pt',weights_only=True)):h.load_state_dict(w0)
    res=dict(seed=seed,method=kind,valid=hist,best=at)
    for part in ['valid','test']:
        z=scores(hs,cache,models,part)
        np.savez(dest/(part+'.npz'),**dict(zip(dom,z)))
        v=np.array([stats(a) for a in z])
        print(kind,seed,part,v.mean(0),flush=True)
        res[part+'_metrics']=v.tolist()
    res.update(seconds=time.time()-start,peakMB=torch.cuda.max_memory_allocated()/1e6)
    (dest/'done.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':
    uid,gs=data_all()
    sets=[data(d) for d in dom]
    last=None
    for key in sys.argv[1:]:
        kind,s=key.split(':'); seed=int(s)
        backbone=('local' if kind=='isolated' else 'fed')+s
        start=time.time()
        if last!=backbone:
            cache=[];models=[]
            for d,sd,g,(n,ds) in zip(dom,torch.load(out/backbone/'best.pt',weights_only=True),gs,sets):
                m=Model(n).cuda()
                m.load_state_dict(sd)
                m.requires_grad_(False).eval();models.append(m)
                cache.append(design(d,ds,uid,g,m))
            last=backbone
        train(seed,kind,models,cache,start)
