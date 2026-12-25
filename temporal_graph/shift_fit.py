"""Conditional likelihood on the previous window. Inference always uses the full catalog."""
from shift_style import *
from types import SimpleNamespace
import torch,scipy.sparse as sp
from scipy.optimize import minimize
import time
def gpu(a):return torch.as_tensor(a,device='cuda')
def f(a):return gpu(np.asarray(a,dtype='f'))
def batches(n):
    for i in range(0,n,256):yield slice(i,min(i+256,n))
def panel(tag,d,j,seed,wrong=False):
    w=root/tag/'profiles'
    prof=np.load(w/f'{d}{j}.npz')
    a=source/tag/f'{d}{j}';q=np.load(a/'q.npz')
    names=list(q['names']) if j<5 else list(np.load(a/'sources.npy'))
    ids=q['ids'];local=prof['style'][ids]
    gid=prof['gid'][ids]
    x=q['x'];N=len(prof['item'])
    ok=x<N;length=ok.sum(1)
    steps=length[:,None]-1-np.arange(x.shape[1])
    rec=np.exp2(-steps.clip(min=0)/2)*ok;rec/=rec.sum(1,keepdims=True)
    # Local prefix freshness is known before ranking.
    t=dates(tag,d,j)[0]
    gap=cut(tag,j)-t[np.arange(len(t)),length-1]
    assert gap.min()>0
    cold=1-np.exp2(-gap/180)
    local=np.column_stack([np.ones(len(ids)),local,cold])
    external=[];active=[];details=[];lifts=[];trust=[]
    for k,s in enumerate(names):
        pf=np.load(w/f'{s}{j}.npz')
        folder=source if j==5 else source.parent/'relations'
        mapping=np.load(folder/tag/(d+str(j))/(s+'ids.npz'))
        ix=np.full(len(prof['gid']),-1,dtype='i')
        ix[mapping['a']]=mapping['b'][mapping['p']] if wrong else mapping['b']
        u=ix[ids];mask=u>=0
        if not wrong:assert np.array_equal(pf['gid'][u[mask]],gid[mask])
        st=pf['style'][u]*mask[:,None]
        # Reliability falls for thin or stale sources. Compare mainstream and adoption preferences
        # in the most recent portion of each history, on each client's own scale.
        reliability=(pf['confidence'][u]/(pf['confidence'][u]+2))**.5*mask
        taste=local[:,4:7]+.5*local[:,7:10]
        shift=(taste-st[:,3:6]-.5*st[:,6:9])**2
        compat=1/(1+.25*shift.mean(1))
        z=np.load(source/'rich'/tag/f'{d}{j}'/f"{k}_{'swap' if wrong else 'real'}.npz")
        obs=z['seq'];mass=z['confidence']
        long=(obs*ok).sum(1)/length
        last=(obs*rec).sum(1)
        # Both effects depend on source evidence. Include the recent deviation from the individual's mean.
        quality=(.35+.65*reliability)*(.5+.5*compat)
        trust.append(quality*(1+.6*np.tanh(2*(last-long)))*mask)
        external.append(st);active.append(mask)
        details.append(np.column_stack([mask,mass,np.log1p(np.maximum(0,z['features'][:,2]+1)),
                 np.tanh(2*long),np.tanh(2*(last-long)),reliability,compat*mask,cold*mask]))
        mat=sp.csr_matrix((z['values'],z['index'],z['offset']),shape=(len(ids),N))
        lifts.append((mat,f(mass),f(z['pi'])))
    return SimpleNamespace(base=np.load(root/tag/str(seed)/f'{d}{j}.npy',mmap_mode='r'),
        y=gpu(q['c'][:,0]).long(),c=gpu(q['c']).long(),uid=gid,local=f(local),external=f(np.stack(external,1)),
        feat=f(np.stack(details,1)),trust=f(np.stack(trust,1)),active=f(np.stack(active,1)),
        item=f(prof['item']),lifts=lifts,n=len(ids),gap=gap,names=names)
def signals(p,sl):
    for mat,mass,prior in p.lifts:
        pi=mass[sl,None]*prior[None,:]
        yield gpu(mat[sl].toarray())-torch.log1p(pi/(.001+pi))
def make_fit(p):
    # Use exact head and 192 stratified draws from remaining local probability mass to
    # approximate log Z. Same quadrature for every competing model. No test-time sampling.
    torch.manual_seed(127)
    buff=[]
    for sl in batches(p.n):
        base=gpu(np.array(p.base[sl]))
        y=p.y[sl,None]
        val,head=base.topk(64,dim=1)
        wt=base.softmax(1);head_mass=wt.gather(1,head)
        wt.scatter_(1,head,0.)
        tail=wt.sum(1,keepdim=True).clamp_min(1.e-12)
        cdf=wt.cumsum(1)
        draw=tail*(torch.arange(192,device='cuda')[None,:]+torch.rand((len(y),1),device='cuda'))/192
        col=torch.searchsorted(cdf,draw).clamp(max=wt.size(1)-1)
        items=torch.cat([y,head,col],1)
        logmass=torch.cat([head_mass,(tail/192).expand(-1,192)],1).clamp_min(1.e-30).log()
        hit=(head==y).any(1)
        L=torch.stack([a.gather(1,items) for a in signals(p,sl)],-1)
        buff.append((items,logmass,hit,L))
    ix,p.logmass,p.hit,p.evidence=[torch.cat(x) for x in zip(*buff)]
    p.attributes=p.item[ix]
def features(p,method):
    active=p.active
    if method=='local':return p.local,None
    if method=='global':return p.local[:,:1],None
    if method=='blind':
        trust=active
    elif method=='no_recent':
        trust=active*(.35+.65*p.feat[:,:,5])
    else:trust=p.trust
    # Use an absolute confidence (not a softmax over possibly two weak sources).
    style=torch.einsum('bs,bsh->bh',trust,p.external)/active.sum(1,keepdim=True).clamp_min(1)
    if method=='blind':return style,active[:,:,None]
    if method=='no_recent':return style,p.feat[:,:,[0,1,2,3,5]]
    return style,p.feat
def prepare(p,mode):
    X,H=features(p,mode)
    if H is not None:
        H=H.clone()
        # center gates near zero except for a separate intercept per source
        H[:,:,1:]=H[:,:,1:]-.5*H[:,:,0:1]
        H[:,:,3:5]+=.5*H[:,:,0:1]
    return X,H
def model(p,mode,pars):
    X,H=prepare(p,mode)
    n=X.shape[1]*p.item.shape[1]
    slopes=X@pars[:n].reshape(X.shape[1],-1)
    g=None
    if H is not None:
        w=pars[n:]
        g=.65*torch.sigmoid(-1.65+w[:2]+H[:,:,1:]@w[2:])*p.active
    return slopes,g
def delta(p,mode,pars):
    b,g=model(p,mode,pars)
    y=torch.bmm(p.attributes,b[:,:,None]).squeeze(2)
    if g is not None:y+=torch.bmm(p.evidence,g[:,:,None]).squeeze(2)
    return y
def train(p,mode,offset=None,ix=None):
    X,H=prepare(p,mode)
    # A common prior across windows. Stronger shrinkage on conditional slopes.
    pen=torch.full((X.shape[1],p.item.shape[1]),150.,device='cuda')
    if H is None:pen[0]=12.
    ridge=pen.ravel()
    if H is not None:ridge=torch.cat([ridge,gpu([.8,.8]+[1.5]*(H.shape[2]-1))])
    rows=slice(None) if ix is None else gpu(ix)
    def loss(x):
        pars=f(x).requires_grad_(True)
        a=delta(p,mode,pars)
        if offset is not None:a=a+offset
        z=p.logmass+a[:,1:]
        # Equal mean contributions from all-item likelihood and an auxiliary top-64 task
        # with 20% weight for the latter. Head membership is defined by the frozen local model.
        full=torch.logsumexp(z,1)-a[:,0]
        top=(torch.logsumexp(z[:,:64],1)-a[:,0])*p.hit
        value=full[rows].sum()+.25*top[rows].sum()/p.hit[rows].float().mean().clamp_min(.05)
        value=value+.5*(ridge*pars.square()).sum()
        value.backward()
        return float(value),pars.grad.cpu().numpy().astype('d')
    res=minimize(loss,np.zeros(len(ridge)),method='L-BFGS-B',jac=True,options={'maxiter':55,'ftol':2e-8})
    return f(res.x),dict(loss=res.fun,nit=res.nit,reason=str(res.message),params=res.x.tolist())

def ranks(s,p,sl):
    c=p.c[sl];v=s.gather(1,c);t=v[:,:1];a=torch.arange(s.size(1),device='cuda')
    return torch.stack([1+((v>t)|((v==t)&(c<c[:,:1]))).sum(1),
                        1+((s>t)|((s==t)&(a<c[:,:1]))).sum(1)])
def fit(p,ix=None):
    make_fit(p);nets={};record={}
    for mode in ['global','local','blind','no_recent','joint']:
        offset=None if mode in ('local','global') else delta(p,'local',nets['local']).detach()
        nets[mode],record[mode]=train(p,mode,offset,ix)
    return nets,record
@torch.no_grad()
def evaluate(p,nets,wrong=False):
    from collections import defaultdict
    rec=defaultdict(list);obs={}
    W={k:model(p,k,v) for k,v in nets.items()}
    for mode,(_,w) in W.items():
        if w is not None:obs[mode+'_gate']=w.cpu().numpy()
    for sl in batches(p.n):
        y=gpu(np.array(p.base[sl]))
        trend=lambda k:W[k][0][sl]@p.item.T
        base=y+trend('local')
        def add(k,s):rec[k].append(ranks(s,p,sl))
        if not wrong:
            add('base',y);add('global',y+trend('global'));add('local',base)
        L=list(signals(p,sl))
        for k in (['joint'] if wrong else ['blind','no_recent','joint']):
            g=W[k][1][sl]
            vote=g[:,0:1]*L[0]+g[:,1:2]*L[1]
            a=trend(k)
            if k=='joint' and not wrong:
                add('style',base+a);add('peer',base+vote)
            add(k,base+a+vote)
    return {**{k:torch.cat(r,1).cpu().numpy() for k,r in rec.items()},**obs}
def run(tag,s):
    time0=time.time();home=root/tag/str(s)
    for d in domains(tag):
        dest=home/(d+'_policy.npz')
        if dest.exists():continue
        save={};detail={}
        for j in [3,4]:
            p=panel(tag,d,j,s)
            # Secondary live replay uses only events strictly before the next forecast.
            ix=None if j==3 else np.flatnonzero(dates(tag,d,4)[1]<cut(tag,5))
            models,info=fit(p,ix)
            detail[j]=dict(count=p.n if j==3 else len(ix),fit=info)
            del p
            for t in ([4,5] if j==3 else [5]):
                key=str(t) if j==3 else 'online'
                p=panel(tag,d,t,s)
                rec=evaluate(p,models)
                rec['gap']=p.gap;rec['id']=p.uid;rec['active']=p.active.any(1).cpu().numpy()
                if j==3:
                    wrong=evaluate(panel(tag,d,t,s,True),models,True)
                    rec['swapped']=wrong['joint']
                save.update({key+'/'+k:v for k,v in rec.items()})
                print(tag,s,d,key,'base local joint',np.round([metrics(rec[k][1]).mean(0) for k in ['base','local','joint']],4).tolist(),round(time.time()-time0,1),flush=True)
                del p
        (home/(d+'_models.json')).write_text(json.dumps(detail,indent=1))
        np.savez(dest,**save)
    print('peak MB',round(torch.cuda.max_memory_allocated()/1.e6),round(time.time()-time0,1))
if __name__=='__main__':
    for arg in sys.argv[1:]:
        tag,s=arg.split(':');run(tag,int(s))
