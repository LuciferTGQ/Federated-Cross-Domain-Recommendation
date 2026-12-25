"""Retain sparse support discarded by 64-D pooling. Read each source
conditionally at every supervised position, before the sampled softmax."""
from bridge_model import *
import bridge_channels as bc
def channel(b,kind,rows,X):
    ix=rows.cpu().numpy()
    c=bc.read(b,kind,ix)
    ids=torch.full((len(b.x),),-1,device='cuda',dtype=torch.long)
    ids[rows]=torch.arange(len(rows),device='cuda')
    tokens=X[rows].cpu().numpy()
    p=gpu(np.stack([bc.selected(v,np.arange(len(ix)),tokens) for v in c],2))
    p*=gpu(tokens<b.n)[:,:,None]
    mass=gpu(np.stack([v.mass for v in c],1))
    eff=gpu(np.stack([v.eff for v in c],1))
    return NS(data=c,idx=ids,p=p,mass=mass,eff=eff)
def gate(m,h,v,u,pos,mem):
    rows=v.idx[u];p=v.p[rows]
    lag=pos[:,None]-torch.arange(p.shape[1],device='cuda')
    valid=(lag>=0).float()
    weight=torch.exp2(-.5*lag.clip(min=0))*valid
    mean=(p*valid[:,:,None]).sum(1)/(pos[:,None]+1)
    recent=(p*weight[:,:,None]).sum(1)/weight.sum(1,keepdim=True)
    state=h-mem.common
    def broad(y):return y[:,None].expand_as(mean)
    features=torch.stack([v.mass[rows],.25*torch.log1p(v.eff[rows]),torch.tanh(2*mean),torch.tanh(2*recent),
              torch.tanh(2*(recent-mean)),broad(F.cosine_similarity(state,mem.vec[u],dim=1)),
              broad(state.norm(dim=1)/mem.scale),broad(torch.log1p(pos.float())*.33),
              broad(mem.agreement[u]),(v.eff[rows]>0).float()],dim=2)
    a=m.trust(features).squeeze(2)
    g=.65*torch.sigmoid(a)*(v.mass[rows]>0)
    delta=.5*mem.scale*mem.mass[u,None]*F.normalize(mem.vec[u]+m.refine(mem.vec[u]),dim=1)
    return a,g,delta
def objective(m,b,x,u,row,k,y,state,gen):
    mem,v=state
    f=m.encode(b.graph)
    z=m.predict(x,u,f)
    q,R=rb.queries(m,x,row,k,1,z);h=q[:,:64]
    cols=torch.randperm(b.n,device='cuda',generator=gen)[:1024]
    table=R[cols].T
    idx=v.idx[u].cpu().numpy();c=cols.cpu().numpy()
    sampled=gpu(np.stack([bc.selected(a,idx,c) for a in v.data],-1))
    # k+1 only enters the supervised choice loss. gate() sees positions <= k.
    votes=torch.cat([v.p[v.idx[u[row]],k+1,None,:],sampled[row]],1)
    a,g,delta=gate(m,h,v,u[row],k,mem)
    pri=rb.graph_votes(m,x,row,k,1,b.n,cols,y)
    def logits(q):
        p=(q*R[y]).sum(1)+m.out.bias[y]
        neg=q@table+m.out.bias[cols]
        return torch.cat([p[:,None],neg.masked_fill(cols==y[:,None],-torch.inf)],1)+F.softplus(m.strength(q[:,:64]))*pri
    def ce(L):return torch.logsumexp(L,1)-L[:,0]
    L=logits(q);loc=ce(L)
    with torch.no_grad():
        gains=torch.stack([loc-ce(L+.325*votes[:,:,j]) for j in [0,1]],1)
        w=gains.abs().clip(max=1)
    risk=(F.binary_cross_entropy_with_logits(a,(gains>0).float(),reduction='none')*w).mean()/w.mean().clamp_min(.01)
    mixed=logits(torch.cat([h+g.mean(1,keepdim=True)*delta,q[:,64:]],1))+(g[:,None,:]*votes).sum(2)
    loss=.5*loc.mean()+.5*ce(mixed).mean()+.05*risk+m.aux(u,None,b.graph,f)
    return loss,torch.stack([loc.mean(),gains.mean(),w.mean(),g.mean(),risk]).detach()
def train_all(t,ds):
    for d in ds:
        b=bundle(t,d,4);batch=transitions(b)
        X=gpu(ed.load(t,d,5)['x']).long()
        for kind,arm in [('real','hybrid'),('wrong','hybridWrong')]:
            pending=[s for s in ed.seeds if not (root/'models'/t/d/str(s)/arm/'done.json').exists()]
            if not pending:continue
            data=channel(b,kind,batch[2],X)
            for s in pending:
                mem=memory(b,s,[kind])[kind]
                train(b,s,arm,(mem,data),batch,objective)
                del mem;gc.collect();torch.cuda.empty_cache()
            del data
        del b,batch,X;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    for t in sys.argv[1:] or ed.domains:train_all(t,ed.domains[t])
