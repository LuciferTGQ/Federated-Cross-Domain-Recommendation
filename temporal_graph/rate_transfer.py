"""Validation-first temporal transfer. Each domain keeps all IDs, candidate logits and histories private."""
from neighbor_data import *
import torch
from scipy.optimize import minimize
device='cuda'
def tensor(x):return torch.as_tensor(x,dtype=torch.float32,device=device)
def view(d,j):
    p=folder(d,j)
    q=panel_q(d,j)
    if d in names:
        x=np.load(p/'style.npz')['traces']
        sty=np.load(p/'context.npz')['local']
    else:
        x=np.load(p/'traces.npy')
        sty=np.load(p/'rhythm.npz')['local']
    h=q['x'];n=len(x)
    t=np.arange(h.shape[1])[None,:]
    l=(q['pos']+1)[:,None]
    xh=np.vstack((x,np.zeros((1,x.shape[1]),'f')))[h]
    avg=xh.sum(1)/l
    wt=np.exp2((t+1-l)/3.)*(h<n)
    recent=np.einsum('bi,bij->bj',wt,xh)/wt.sum(1,keepdims=True)
    # History context and direction in time live in common coordinates. Item and user IDs do not.
    profile=np.column_stack([np.ones(len(h)),sty,avg,recent-avg])
    # Piecewise linear basis for decayed popularity, sparsity and time since last event.
    item=np.column_stack([x,np.maximum(x,0)])
    return tensor(profile),tensor(item)
def block(d,j):
    p=folder(d,j)
    q=panel_q(d,j);c=q['c']
    if j<3:g=graph_scores(d,j)
    else:
        if d in names:g=graph_scores(d,j)
        else:g=np.take_along_axis(graph_scores(d,j),c,1)
    profile,item=view(d,j)
    return profile,item,torch.as_tensor(c,dtype=torch.long,device=device),tensor(g)
def estimate(units,n):
    m=units[0][1].shape[1]
    def objective(a):
        w=tensor(a.reshape(n,m));gradient=torch.zeros_like(w)
        total=torch.zeros((),device=device)
        for profile,items,c,base in units:
            # Each cutoff and domain contributes its own mean gradient.
            for i in range(0,len(c),4096):
                sl=slice(i,i+4096)
                f=items[c[sl]]
                y=base[sl]+torch.bmm(f,(profile[sl,:n]@w).unsqueeze(-1)).squeeze(-1)
                total+=(torch.logsumexp(y,1)-y[:,0]).sum()/len(c)
                e=y.softmax(1);e[:,0]-=1.
                gradient+=profile[sl,:n].T@torch.bmm(e[:,None,:],f).squeeze(1)/len(c)
        return float(total)/len(units)+.03*a@a,gradient.cpu().numpy().ravel().astype('d')/len(units)+.06*a
    fit=minimize(objective,np.zeros(n*m),jac=True,method='L-BFGS-B',options={'maxiter':55,'ftol':1e-7})
    return fit.x.reshape(n,m)
def predict(params,b):
    profile,items,c,base=b
    w=tensor(params);z=base.clone()
    for i in range(0,len(c),512):
        sl=slice(i,i+512)
        z[sl]+=torch.bmm(items[c[sl]],(profile[sl,:len(w)]@w)[:,:,None]).squeeze(-1)
    ranks=1+((z>z[:,:1])|((z==z[:,:1])&(c<c[:,:1]))).sum(1)
    return metrics(ranks.cpu().numpy()).mean(0)
def experiment(tag,domains):
    fits={d:{} for d in domains}
    units={d:[block(d,j) for j in [1,2]] for d in domains}
    for d in domains:fits[d]['base']=np.zeros((1,20))
    for label,n in [('item',1),('sequence',27)]:
        pool=estimate(sum(units.values(),[]),n)
        for d in domains:
            own=estimate(units[d],n)
            fits[d][label+'Local']=own
            fits[d][label+'Fed']=pool
            # Midpoint fixed a priori. No domain-specific validation search.
            fits[d][label+'Blend']=(own+pool)*.5
    del units
    log={}
    for d in domains:
        b=block(d,3)
        log[d]={k:predict(w,b).tolist() for k,w in fits[d].items()}
    out={k:np.mean([log[d][k] for d in domains],0).tolist() for k in next(iter(log.values()))}
    for k,v in out.items():print(tag,k,np.round(v,4),flush=True)
    (export/(tag+'_rate_valid.json')).write_text(json.dumps(dict(domains=log,macro=out),indent=1))
    np.savez(bank/(tag+'_rate.npz'),**{d+'_'+k:w for d,a in fits.items() for k,w in a.items()})
if __name__=='__main__':
    torch.set_num_threads(2)
    for tag,domains in [('douban',dom),('expanded',names)]:experiment(tag,domains)
