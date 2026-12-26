"""Calibrate local evidence, then learn transfer through the last recurrent update.
Each receiving domain computes its own loss and gradient. The only shared
learnable parameters are scalars or slopes in a common feature coordinate system.
"""
import sys,time,json,gc
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import minimize
from sparse_summary import metrics
from rel_cache import ed,gpu,home,out,pool,available,round_cooling
# Evaluate future panels only after freezing the models.
run=home/'fp64'
folds={'a17':('amazon',[41],[42,43]),'a18':('amazon',[41,42,43],[6,7]),
       'd16':('douban',[5,6],[7,8]),'d17':('douban',[5,6,7,8],[9,10,11]),
       'return':('amazon',[41,42,43],[21,22])}
def source(t,d,s,j):
    if t=='amazon':
        f=Path('private/renew/train')/str(s)/str(2017 if j>=40 else 2018)/d/'last.pt'
        state=torch.load(f,map_location='cpu',weights_only=True)['model']
    else:
        f=Path('private/bridge/models')/t/d/str(s)/'local'/'model.pt'
        state=torch.load(f,map_location='cpu',weights_only=True)
    return {k:gpu(v) for k,v in state.items() if k=='mix_logit' or k=='out.weight' or k.startswith(('seq.','strength.'))}
def covariates(p):
    # All predictors have fixed scales. Historical agreement, calendar gaps,
    # concentration, recent score dispersion and logit separation at forecast.
    gap,n,mean,std,c30,c90,c365=p.ctx.T
    return np.column_stack([np.ones(len(n)),(gap-4)/2,n-2,mean-3,std-1,
        c30,c90,c365-1,p.agree,(p.score[:,0]-p.score[:,9])-.8,p.recent.std(1)-.6,
        p.recent[:,:10].mean(1)-p.recent.mean(1)]).clip(-3,3).astype('f')
def batch(t,d,j,s,state,train):
    with np.load(out(t,d,j,s)) as f:
        select=f['rank']<=512 if train else slice(None)
        z=NS(**{k:f[k][select] for k in f if k!='cut'},cut=int(f['cut']))
    coef=json.loads((pool.home/'model'/t/str(s)/'fit0.json').read_text())
    w=np.asarray(coef['local']['coef']).reshape(4,3)
    a,b,c=w[0]+w[1+ed.domains[t].index(d)]
    base=(1+a)*z.score.astype(float)+b*z.pop+c*z.trend
    p=NS(state=state,uid=z.uid,day=z.day,cut=z.cut,rank=z.rank,active=z.ctx[:,5]>0,
         x=gpu(covariates(z)),target=gpu(z.rank-1).long(),base=gpu(base.astype('f')),
         r=gpu((z.recent-z.recent.mean(1,keepdims=True)).astype('f')),domain=d,j=j)
    p.vote=[torch.asinh(10*gpu(a)) for a in (z.peer,z.wrong)]
    p.memory=[gpu(a) for a in (z.real,z.swap)]
    p.cols=gpu(z.cols).long()
    p.graph=gpu(z.graph);p.previous=gpu(z.prev);p.hidden=gpu(z.hidden)
    p.inner=F.linear(gpu(z.item),state['seq.weight_ih_l0'],state['seq.bias_ih_l0']).chunk(3,1)
    p.old=step(p,p.previous)
    p.bias=F.linear(p.hidden,state['strength.weight'],state['strength.bias'])
    if train:
        for name,v in vars(p).items():
            if torch.is_tensor(v) and v.is_floating_point():setattr(p,name,v.double())
        p.inner=tuple(x.double() for x in p.inner)
        p.memory=[x.double() for x in p.memory];p.vote=[x.double() for x in p.vote]
        p.state={k:v.double() for k,v in state.items()}
        p.old=step(p,p.previous)
        p.bias=F.linear(p.hidden,p.state['strength.weight'],p.state['strength.bias'])
    return p

def step(p,h):
    # Same gates and candidate nonlinearity as the checkpoint's nn.GRU.
    r,i,n=p.inner
    a,b,c=F.linear(h,p.state['seq.weight_hh_l0'],p.state['seq.bias_hh_l0']).chunk(3,1)
    update=torch.sigmoid(i+b)
    val=torch.tanh(n+torch.sigmoid(r+a)*c)
    return val+update*(h-val)
def recurrent(p,strength,wrong,vector=None):
    # Injection BEFORE reset/update gates, not another item-ranking vote.
    weight=p.state['out.weight']
    state=step(p,p.previous+strength[:,None]*(p.memory[int(wrong)] if vector is None else vector))
    diff=(state-p.old)*p.state['mix_logit'].sigmoid()
    slope=F.softplus(p.bias+F.linear(diff,p.state['strength.weight']))-F.softplus(p.bias)
    if hasattr(p,'table'):
        logit=torch.bmm(p.table,diff[:,:,None]).squeeze(2)
    else:
        logit=torch.cat([torch.bmm(weight[c],v[:,:,None]).squeeze(2) for c,v in zip(p.cols.split(256),diff.split(256))])
    return logit+slope*p.graph
def fit(panels,func,start,ridge,bounds):
    # Constrained Gaussian shrinkage. Optimize the pooled conditional log likelihood.
    def value(x):
        theta=gpu(x).requires_grad_(True)
        cost=0.
        for p in panels:
            score=func(p,theta)
            delta=score-score.gather(1,p.target[:,None])
            loss=torch.logsumexp(delta,1).double().sum()
            loss.backward()
            cost=cost+loss.detach()
        return float(cost)+.5*np.sum(x*x*ridge),theta.grad.cpu().numpy().astype(float)+x*ridge
    res=minimize(value,np.array(start,float),method='L-BFGS-B',jac=True,bounds=bounds,
                 options={'maxiter':60,'ftol':1e-9,'gtol':.0001})
    if not np.isfinite(res.fun):raise RuntimeError(res.message)
    return dict(coef=res.x.tolist(),objective=float(res.fun),status=str(res.message),iterations=int(res.nit))
def local(p,w):
    return p.base+.5*torch.tanh(p.x[:,:len(w)]@w)[:,None]*p.r
def prepare(p,cfg):
    w=gpu(np.array(cfg['local']['coef'])).to(p.x.dtype)
    p.rel=(2*(p.x@w)).sigmoid()
    p.anchor=local(p,w)
    p.factor=2*(1-p.rel)
def transfer(p,w,mechanism,factor,wrong=False):
    y=p.anchor
    if mechanism in ['gru','joint']:y=y+recurrent(p,w[0]*factor,wrong)
    if mechanism in ['vote','joint']:y=y+(w[-1]*factor)[:,None]*p.vote[int(wrong)]
    return y
def setting(tag,s):
    return run/'models'/('a18' if tag=='return' else tag)/f'{s}.json'
def training(tag,s):
    path=setting(tag,s)
    if path.exists():return
    if tag=='return':raise ValueError('fit a18 first')
    t,js,_=folds[tag]
    path.parent.mkdir(exist_ok=True,parents=True)
    start=time.time();torch.cuda.reset_peak_memory_stats()
    panels=[]
    for d in ed.domains[t]:
        state=source(t,d,s,js[0])
        for j in js:
            p=batch(t,d,j,s,state,True)
            p.table=p.state['out.weight'][p.cols]
            panels.append(p)
    dimension=panels[0].x.shape[1]
    cfg={'n':[len(p.uid) for p in panels],'through':max(int(p.day.max()) for p in panels)}
    for name,k in [('scalar',1),('local',dimension)]:
        cfg[name]=fit(panels,local,[0.]*k,np.r_[12.,np.full(k-1,48.)],[(None,None)]*k)
    for p in panels:prepare(p,cfg)
    for mode in ['gru','vote','joint']:
        dim=2 if mode=='joint' else 1
        for control in ['fixed','rel','wrong']:
            def trial(p,w):
                factor=torch.ones_like(p.factor) if control=='fixed' else p.factor
                return transfer(p,w,mode,factor,control=='wrong')
            ridge=([2.] if mode!='vote' else [])+([32.] if mode!='gru' else [])
            cfg[mode+'_'+control]=fit(panels,trial,[.1]*dim,np.array(ridge),[(0.,4.)]*dim)
    cfg['seconds']=time.time()-start
    cfg['peakMB']=torch.cuda.max_memory_allocated()/1e6
    path.write_text(json.dumps(cfg,indent=2))
    print('fit',tag,s,round(cfg['seconds'],1),np.round(cfg['joint_rel']['coef'],4),flush=True)
def rank(p,L):
    pos=p.target.clamp(max=511)
    ref=L.gather(1,pos[:,None])
    new=1+((L>ref)|((L==ref)&(torch.arange(512,device='cuda')<pos[:,None]))).sum(1)
    return torch.where(p.target<512,new,p.target+1).cpu().numpy()
def quality(p,L):
    pos=p.target.clamp(max=511)
    return (L.gather(1,pos[:,None]).flatten()-torch.logsumexp(L,1)).cpu().numpy()
def dest(tag,s,d,j):return run/'pred'/tag/str(s)/f'{d}{j}.npz'
@torch.no_grad()
def predict(tag,s):
    t,_,js=folds[tag]
    fit=json.loads(setting(tag,s).read_text())
    co=lambda name:gpu(np.asarray(fit[name]['coef'],'f'))
    for d in ed.domains[t]:
        state=None
        for j in js:
            path=dest(tag,s,d,j)
            if not available(t,d,j) or path.exists():continue
            path.parent.mkdir(exist_ok=True,parents=True)
            if state is None:state=source(t,d,s,j)
            p=batch(t,d,j,s,state,False)
            assert fit['through']<p.cut
            prepare(p,fit)
            p.table=p.state['out.weight'][p.cols]
            R={'base':p.rank,'cal':rank(p,p.base),'local':rank(p,p.anchor),'scalar':rank(p,local(p,co('scalar')))}
            diag={'prob':p.rel.cpu().numpy(),'ll_base':quality(p,p.base),'ll_local':quality(p,p.anchor),
                  'value':quality(p,p.base)-quality(p,p.base-p.r)}
            # Reassign only gate magnitudes, preserve every receiver's own state and evidence.
            gen=np.random.default_rng(6281+s+j)
            ix=np.arange(len(p.uid));available_peer=(p.memory[0].norm(dim=1)>0).cpu().numpy()
            for flag in (False,True):
                take=np.flatnonzero(available_peer==flag);ix[take]=gen.permutation(take)
            for mode in ['gru','vote','joint']:
                for name in ['rel','fixed','wrong','swap','shuffle','rule']:
                    current={'swap':'rel','shuffle':'rel','rule':'fixed'}.get(name,name)
                    factor={'fixed':torch.ones_like(p.factor),'shuffle':p.factor[gpu(ix).long()],
                            'rule':gpu(~p.active).float()}.get(name,p.factor)
                    L=transfer(p,co(mode+'_'+current),mode,factor,name in ['wrong','swap'])
                    R[mode+'_'+name]=rank(p,L)
                    if name=='rel':diag['ll_'+mode]=quality(p,L)
            np.savez(path,uid=p.uid,active=p.active,**diag,**R)
            del p
    print('test',tag,s,flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:
        for s in ed.seeds:
            round_cooling.cool()
            training(tag,s);gc.collect();torch.cuda.empty_cache()
            predict(tag,s);gc.collect();torch.cuda.empty_cache()
