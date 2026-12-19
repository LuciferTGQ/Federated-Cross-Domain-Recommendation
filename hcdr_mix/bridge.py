"""Training-only graph evidence. A source releases only its top-256 weighted user neighbours."""
from pathlib import Path
import os,logging
import torch
from torch.nn import functional as F
import numpy as np
arm=os.environ['BMM_ARM']
def matrix(c):
    f=Path('data')/(c.domain+('_FKCB' if c.domain in ('Food','Kitchen','Clothing','Beauty') else '_BMM'))/'train_data.txt'
    ui=torch.as_tensor(np.loadtxt(f,dtype=np.int64),device=c.trainer.device)
    x=torch.zeros((c.num_users,c.num_items),device=ui.device)
    x[ui[:,0],ui[:,1]]=1
    return x
def message(x):
    b=F.normalize(x/x.sum(0).clamp_min(1).sqrt(),dim=1)
    sim=b@b.T
    sim.fill_diagonal_(0)
    v,j=sim.topk(256)
    # Ties of zero have no influence.
    return j,F.normalize(v,p=1,dim=1)
def local(x):
    # Sum item-cosine similarities with the querying user's own co-occurrences removed.
    f=x.sum(0).clamp_min(1)
    b=x/f.sqrt()
    k=b@x.T
    k.fill_diagonal_(0)
    a=k@b-x*((f-1)/f)
    a=a.clamp_min(0)*torch.sqrt(f/(f-x).clamp_min(1))
    return torch.log(.03+a)
def ratios(x,messages,seed):
    # Predict target item frequencies from source neighbours. No self-votes.
    h=F.normalize(x,p=1,dim=1)
    base=(h.sum(0)-h)/(len(h)-1)
    rs=[torch.ones_like(x)]
    for idx,w in messages:
        q=x.new_zeros((len(x),len(x)))
        q.scatter_(1,idx,w)
        if 'S' in arm:
            perm=torch.as_tensor(np.random.default_rng(seed).permutation(len(x)),device=x.device)
            q=q[perm][:,perm]
        vote=q@h
        vote=torch.where(q.sum(1,keepdim=True)>0,vote,base)
        # Empirical shrinkage to the null controls rare-item variance.
        # A uniform item pseudo-observation regularizes both rates.
        r=.5+.5*(vote+1/x.shape[1])/(base+1/x.shape[1])
        rs.append(torch.where(base>0,r,torch.ones_like(r)))
    return torch.stack(rs,dim=-1)
def fit(x,r):
    u,i=x.nonzero(as_tuple=True)
    z=r[u,i]
    prior=torch.ones(z.size(1),device=x.device)/z.size(1)
    # EM for the target domain mixture, with a symmetric pseudo-count.
    if 'E' not in arm:
        for _ in range(10):
            resp=F.normalize(z*prior,p=1,dim=1)
            prior=F.normalize((resp.sum(0)+1),p=1,dim=0)
    resp=F.normalize(z*prior,p=1,dim=1)
    counts=torch.zeros((len(x),len(prior)),device=x.device)
    counts.index_add_(0,u,resp)
    # Shrink user-level responsibilities to eight equivalent domain-level observations.
    counts=counts+8*prior
    if 'P' not in arm and 'S' not in arm:
        counts=prior.expand(len(x),-1)
    return prior,counts
@torch.no_grad()
def prepare(clients):
    share=any(t in arm for t in 'PEWS')
    messages=[message(matrix(c)) for c in clients] if share else []
    for j,c in enumerate(clients):
        t=c.trainer
        x=matrix(c)
        t.hist_score=local(x) if 'D' in arm else None
        t.ratios=None
        if share:
            others=[(k,p) for k,p in enumerate(messages) if j!=k]
            t.ratios=ratios(x,[p for k,p in others],t.args.seed+92043)
            t.prior,t.counts=fit(x,t.ratios)
            w=F.normalize(t.counts,p=1,dim=1)
            logging.info('Mixture %s sources=%s domain=%s user_sd=%s',c.domain,
                ['null']+[clients[k].domain for k,p in others],t.prior.tolist(),w.std(0).tolist())
@torch.no_grad()
def evidence(t,users,items,train):
    s=t.hist_score[users[:,None],items] if t.hist_score is not None else torch.zeros_like(items,dtype=torch.float32)
    if t.ratios is not None:
        rw=t.ratios[users[:,None],items]
        a=t.counts[users]
        if train and ('P' in arm or 'S' in arm):
            a=a-F.normalize(rw[:,0]*t.prior,p=1,dim=1)
        weight=F.normalize(a,p=1,dim=1)
        lift=(rw*weight[:,None]).sum(-1).clamp_min(1e-8).log()
        s=s+torch.tanh(lift)
    return s
def pair(u,v):
    return 2.*(F.normalize(u,dim=-1).unsqueeze(1)*F.normalize(v,dim=-1)).sum(-1)
def rec(t,u,pos,neg):
    if 'D' in arm or 'N' in arm:
        v=torch.cat([pos[:,None,:],neg],1)
        logits=pair(u,v)+t.graph_prior
        return -F.log_softmax(logits,dim=1)[:,0].mean()
    a=t.discri(u,pos).flatten()+t.graph_prior[:,0]
    b=t.discri(u,neg).squeeze(-1)+t.graph_prior[:,1:]
    return F.softplus(-a).mean()+F.softplus(b).mean()
def predict(t,users,items,ue,ve,us,vs):
    if 'D' in arm or 'N' in arm:
        rating=.5*(pair(ue,ve)+pair(us,vs))
    else:
        rating=t.discri(ue+us,ve+vs).squeeze(-1)
    return rating+evidence(t,users,items,False)
def hcl(t,u,aug):
    # Query one row per observation, classify its index in the full second view.
    v=F.normalize(t.model.lo_model.aug_U_s,dim=1)
    z=F.normalize(u,dim=1)
    return .1*F.cross_entropy(z@v.T/.2,t.batch_ids)
