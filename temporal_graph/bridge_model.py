"""Temporal HCDR. From an earlier checkpoint, learn how a peer state changes
the next-item loss. No item frequencies, item pairs or labels leave a domain.
"""
import sys,time,json,gc
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
import torch.nn.functional as F
import bridge_edges as ed
import relation_backbone as rb
from relation_backbone import gpu,round_cooling
from wide_train import frame
root=ed.root
epochs=2
torch.backends.cuda.matmul.allow_tf32=False
torch.set_num_threads(2)
def bundle(t,d,j):
    z=ed.load(t,d,j)
    h=ed.matrix(z);n=h.shape[1]
    home=ed.directory(t,d,j)
    with np.load(home/'lookup.npz') as a: lookup=(gpu(a['a']),gpu(a['v']))
    b=NS(t=t,domain=d,n=n,j=j,z=z,h=h,gids=gpu(z['uid']),graph=frame(h,2 if j==4 else 3),
         lookup=[None,lookup],x=gpu(z['x']).long(),last=gpu(z['length']).long()-1)
    return b
def warm(b,s):
    torch.manual_seed(s)
    m=rb.make(b,'recent',True)
    if b.t=='amazon':
        home=Path('private/renew')
        d=b.domain
        prev=home/'train'/str(s)/'2017'/d/'last.pt'
        state=torch.load(prev,map_location='cpu',weights_only=True)['model']
        keys=lambda year:(home/'frames'/str(year)/d/'catalog').read_bytes().splitlines()
        ids={k:i for i,k in enumerate(keys(2018))}
        mapping=torch.as_tensor([ids[k] for k in keys(2017)])
        assert np.array_equal(np.load(home/'frames'/'2017'/d/'data.npz')['uid'],b.z['uid'])
        for k in ['enc.hi_model.item_emb_e.weight','enc.lo_model.item_emb_s.weight','out.weight','out.bias']:
            v=m.state_dict()[k].cpu()
            v[mapping]=state[k];state[k]=v
    else:
        home=Path('private/temporal_graph/pairing')/f'recent_silent_{s}'/'best.pt'
        state=torch.load(home,map_location='cpu',weights_only=True)[ed.domains['douban'].index(b.domain)]
    m.load_state_dict(state)
    return m
def net(b,s):
    m=warm(b,s)
    # Use the same architecture and initialization on identity, placebo, and local paths.
    m.trust=nn.Sequential(nn.Linear(10,16),nn.Tanh(),nn.Linear(16,1)).cuda()
    m.refine=nn.Linear(64,64,bias=False).cuda()
    nn.init.zeros_(m.refine.weight)
    return m
def last_states(m,b,f):
    h=[]
    for u in torch.arange(len(b.x),device='cuda').split(1024):
        h.append(m.predict(b.x[u],u,f)[torch.arange(len(u),device='cuda'),b.last[u].clamp_min(0)])
    return torch.cat(h,0)*(b.last>=0)[:,None]
def neighbors(b,states,kind):
    # Source ranks pairs of aligned users; the destination pools its own HCDR states.
    # Subtract the degree-weighted common component to stop popular peers dominating.
    path=ed.directory(b.t,b.domain,b.j)
    peers=[]
    for k in range(2):
        A=sp.load_npz(path/f'{kind}{k}.npz')
        mass=A.sum(1).A1
        eff=mass**2/(A.multiply(A).sum(1).A1+1.e-10)
        S=rb.sp.csr_matrix(A)
        mat=torch.sparse_csr_tensor(gpu(S.indptr),gpu(S.indices),gpu(S.data),size=S.shape)
        m=gpu(mass)
        pooled=torch.sparse.mm(mat,states)
        centered=pooled-m[:,None]*(pooled.sum(0)/m.sum().clamp_min(1.e-6))
        direction=F.normalize(centered,dim=1)
        peers.append((direction,m,gpu(eff)))
    delta=torch.stack([p[0] for p in peers],1)
    conf=torch.stack([p[1] for p in peers],1)
    eff=torch.stack([p[2] for p in peers],1)
    sig=(conf/(conf+.15))*(eff/(eff+2.)).sqrt()
    vec=(delta*sig[:,:,None]).sum(1)
    return NS(vec=F.normalize(vec,dim=1),mass=sig.max(1).values,eff=eff.sum(1).log1p(),
              agreement=(delta[:,0]*delta[:,1]).sum(1),common=states.mean(0),
              scale=(states-states.mean(0)).norm(dim=1).mean().clamp(.5,8.))
@torch.no_grad()
def memory(b,s,kinds):
    m=warm(b,s).eval()
    f=m.encode(b.graph)
    states=last_states(m,b,f)
    return {a:neighbors(b,states,a) for a in kinds}
def adapt(m,h,seq,users,pos,mem):
    v=mem.vec[users];mass=mem.mass[users]
    state=h.detach()-mem.common
    current=seq.detach()
    features=torch.stack([mass,mem.eff[users]*.25,mem.agreement[users],
        F.cosine_similarity(state,v,dim=1),F.cosine_similarity(current,v,dim=1),
        F.cosine_similarity(current,state,dim=1),state.norm(dim=1)/mem.scale,
        torch.log1p(pos.float())*.33,(v*state).abs().sum(1)/mem.scale,
        (mem.eff[users]>0).float()],dim=1)
    odds=m.trust(features).flatten()
    # No source support -> identically zero update. The residual is inside the
    # 64-dimensional sequence state, before both the neural output and graph readout.
    direction=F.normalize(v+m.refine(v),dim=1)
    d=.5*mem.scale*mass[:,None]*direction
    return d,odds
def objective(m,b,x,u,row,k,y,mem,gen):
    f=m.encode(b.graph)
    z=m.predict(x,u,f)
    q,R=rb.queries(m,x,row,k,1,z)
    h=q[:,:64]
    cols=torch.randperm(b.n,device='cuda',generator=gen)[:1024]
    table=R[cols].T
    g=rb.graph_votes(m,x,row,k,1,b.n,cols,y)
    def score(q):
        p=(q*R[y]).sum(1)+m.out.bias[y]
        neg=q@table+m.out.bias[cols]
        return torch.cat([p[:,None],neg.masked_fill(cols==y[:,None],-torch.inf)],1)+F.softplus(m.strength(q[:,:64]))*g
    def ce(z):return torch.logsumexp(z,1)-z[:,0]
    base=score(q)
    cost=ce(base);diag=[cost.detach().mean()]
    if mem is not None:
        delta,a=adapt(m,h,f[1][x[row,k]],u[row],k,mem)
        one=score(torch.cat([h+delta,q[:,64:]],1))
        # Loss difference on the SAME transition, target, sampled negatives and dropout draw.
        # Do not backpropagate through the utility label. Each decision has an actual payoff.
        diff=(cost-ce(one)).detach()
        weight=diff.abs().clamp(max=1.)
        binary=(diff>0).float()
        gate_loss=(F.binary_cross_entropy_with_logits(a,binary,reduction='none')*weight).mean()/weight.mean().clamp_min(.01)
        mixed=score(torch.cat([h+a.sigmoid()[:,None]*delta,q[:,64:]],1))
        cost=.5*cost+.5*ce(mixed)
        extra=.05*gate_loss
        diag.extend([diff.mean(),weight.mean(),a.sigmoid().mean(),gate_loss.detach()])
    else:extra=0.
    return cost.mean()+extra+m.aux(u,None,b.graph,f),torch.stack(diag).detach()
def transitions(b):
    z=ed.load(b.t,b.domain,5)
    assert int(z['n'])==b.n and np.array_equal(z['uid'],b.z['uid'])
    X=z['x'];x=gpu(X[:,:-1]).long()
    use=(z['t'][:,1:]>=b.z['cut'])&(X[:,1:]<b.n)
    y=gpu(np.where(use,X[:,1:],-1)).long()
    return x,y,torch.where((y>=0).any(1))[0]
def train(b,s,arm,mem,batch,objective_fn=objective):
    path=root/'models'/b.t/b.domain/str(s)/arm
    path.mkdir(parents=True,exist_ok=True)
    if (path/'done.json').is_file():return
    x,y,users=batch
    started=time.time();torch.cuda.reset_peak_memory_stats()
    m=net(b,s)
    extra=[*m.trust.parameters(),*m.refine.parameters()]
    base=[p for p in m.parameters() if all(p is not e for e in extra)]
    opt=torch.optim.Adam([{'params':base,'lr':.0006},{'params':extra,'lr':.004}],foreach=False)
    gen=torch.Generator(device='cuda').manual_seed(s+312)
    logs=[]
    for epoch in range(epochs):
        ckpt=path/'epoch.pt'
        if epoch==0 and ckpt.exists():
            saved=torch.load(ckpt,weights_only=True,map_location='cpu')
            m.load_state_dict(saved['model']);opt.load_state_dict(saved['opt'])
            logs=saved['logs'];del saved
            continue
        m.train();trace=[];torch.manual_seed(104000+s+epoch);gen.manual_seed(31000+s+epoch)
        for u in users[torch.randperm(len(users),device='cuda')].split(896):
            round_cooling.cool()
            row,pos=torch.where(y[u]>=0)
            opt.zero_grad(set_to_none=True)
            loss,diag=objective_fn(m,b,x[u],u,row,pos,y[u][row,pos],mem,gen)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),5)
            opt.step();trace.append(torch.cat([loss.detach()[None],diag]))
            del loss
        report=torch.stack(trace).mean(0).cpu().tolist()
        if not np.isfinite(report).all():raise ValueError(report)
        logs.append(report)
        print(b.domain,s,arm,epoch+1,np.round(report,5),round(time.time()-started,1),flush=True)
        if epoch==0:
            tmp=path/'partial.pt';torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),logs=logs),tmp)
            tmp.replace(ckpt)
    # Checkpoints for both stages stay local. A restart only needs the last completed epoch.
    tmp=path/'partial.pt';torch.save(m.state_dict(),tmp);tmp.replace(path/'model.pt')
    done=dict(data=b.t,domain=b.domain,seed=s,arm=arm,epochs=epochs,users=len(users),transitions=int((y>=0).sum()),
              seconds=round(time.time()-started,2),peakMB=round(torch.cuda.max_memory_allocated()/1.e6),logs=logs)
    (path/'done.json').write_text(json.dumps(done))
def runner(t,ds,ss):
    for d in ds:
        b=bundle(t,d,4);batch=transitions(b)
        for s in ss:
            todo=[a for a in ['local','real','wrong'] if not (root/'models'/t/d/str(s)/a/'done.json').exists()]
            if not todo:continue
            bank=memory(b,s,['real','wrong'])
            for a in todo:
                train(b,s,a,bank.get(a),batch);gc.collect();torch.cuda.empty_cache()
            del bank
        del b,batch;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    t=sys.argv[1]
    runner(t,sys.argv[3:] or ed.domains[t],list(map(int,sys.argv[2].split(','))))
