"""FedHCDR only. Each domain produces a scalar from the pre-update low branch."""
import os,json,torch,numpy as np
from torch.nn import functional as F
from dataloader import RecDataloader
mode=os.environ['AGG_ARM']
def prepare(clients):
    n=clients[0].num_users
    # No test labels enter sampling, the gradient, or model selection.
    reserved=set(np.random.default_rng(42).choice(n,256,replace=False))
    for c in clients:
        for split in ['valid','test']:
            attr=split+'_dataloader'
            loader=getattr(c,attr)
            ds=loader.dataset
            if split=='valid':
                batch=sorted([(uid,r) for uid,r in zip(ds.user_ids,ds.prep_interactions) if uid in reserved])
                u,i,neg=zip(*[(uid,r[0],r[1][:99]) for uid,r in batch])
                assert len(u)==256
                c.probe=tuple(torch.as_tensor(np.asarray(arr),device=c.device,dtype=torch.long) for arr in [u,i,neg])
            kept=[(uid,r) for uid,r in zip(ds.user_ids,ds.prep_interactions) if uid not in reserved]
            ds.user_ids,ds.prep_interactions=map(list,zip(*kept))
            setattr(c,attr,RecDataloader(ds,batch_size=loader.batch_size,shuffle=False))
            setattr(c,'n_samples_'+split,len(kept))
            if split=='test':np.save(c.domain+'-order.npy',ds.user_ids)
        c.obs=0.
def before(c):
    if mode in ('size','uniform'):return
    c.model.eval()
    c.trainer.discri.eval()
    u,i,neg=c.probe
    c.model.graph_convolution_lo(c.UU_adj,c.VV_adj,c.M)
    hs,vs=c.model.forward_lo(u,torch.cat([i[:,None],neg],1))
    score=c.trainer.discri(hs,vs).reshape(len(i),-1)
    loss=F.softplus(-score[:,0]).mean()+F.softplus(score[:,1:]).mean()
    params=list(c.model.lo_model.user_hyper_gcn_lo.parameters())
    c.initial=[p.detach().clone() for p in params]
    c.probe_grad=torch.autograd.grad(loss,params,allow_unused=True)
    c.lr0=c.trainer.lo_optimizer.param_groups[0]['lr']
@torch.no_grad()
def after(c):
    if mode in ('size','uniform'):return
    parts=[((w0-w)*g).sum() for g,w0,w in zip(c.probe_grad,c.initial,c.model.lo_model.user_hyper_gcn_lo.parameters()) if g is not None]
    c.obs=float(torch.stack(parts).sum().item()/c.lr0)
    del c.probe_grad,c.initial
def update(clients,r):
    s=np.array([c.obs for c in clients])
    old=np.array([c.train_weight for c in clients])
    t=500*np.log1p(s.sum()) if s.sum()>1e5 else 500.
    # Fixed, scale-free sensitivity check. Not the published temperature.
    z=(s-s.mean())/max(1e-8,s.std()) if mode=='scaled' else s/t
    p=np.exp(z-z.max())
    p/=p.sum()
    weights=old if mode=='size' else .9*old+.1*p
    for c,w in zip(clients,weights):c.train_weight=float(w)
    with open('contributions.jsonl','a') as f:
        f.write(json.dumps(dict(round=r,score=s.tolist(),softmax=p.tolist(),weights=weights.tolist()),allow_nan=False)+'\n')
