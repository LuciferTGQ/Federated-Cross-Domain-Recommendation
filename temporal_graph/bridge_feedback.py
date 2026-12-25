"""Does a source that explained a user's intervening actions help at the next origin?
The future utility is an outcome only. Policies see past evidence and current support.
"""
import csv,json
from types import SimpleNamespace as NS
import numpy as np
import scipy.sparse as sp
import torch
from scipy.special import expit
import bridge_edges as ed
import bridge_stats as st
import bridge_trust as tr
from renew_votes import cast

out=ed.root/'feedback'
def channel(t,d,j,k,z,rows,T):
    E=sp.load_npz(ed.directory(t,d,j)/f'real{k}.npz')
    v=cast(E,T,rows,z['x'][rows])
    return NS(W=sp.csr_matrix((v['values'],v['index'],v['offset']),shape=(len(rows),T.shape[1])),
              pi=v['pi'],mass=v['confidence'])
def gpu(x):return torch.as_tensor(x,device='cuda')
@torch.no_grad()
def evidence(t,d,j,z,rows,labels):
    # P0 proportional to (1 + year-decayed mass)*(1 + 100*local item KNN).
    # Exact normalization on the available unseen catalog, independently per source.
    M=st.make(z);h=ed.matrix(z);T=tr.normalized(h)
    channels=[channel(t,d,j,k,z,rows,T) for k in (0,1)]
    active=np.stack([v.mass>0 for v in channels],1)
    base=gpu(np.exp(M.F[:,0])*(np.bincount(z['item'],minlength=M.n)>0))
    scores=[]
    for a in range(0,len(rows),96):
        sl=slice(a,a+96);idx=rows[sl]
        p=gpu(((M.query[idx]@M.tr)@M.Z).toarray()).mul_(100).add_(1).mul_(base)
        hist=h[idx].tocoo()
        p[gpu(hist.row).long(),gpu(hist.col).long()]=0
        p/=p.sum(1,keepdim=True)
        y=gpu(labels[sl]).long()
        ok=(y>=0)&(y<M.n)
        y=y.clamp(0,M.n-1)
        ok &= p.gather(1,y)>0
        batch=[]
        for v in channels:
            bg=gpu(v.mass[sl])[:,None]*gpu(v.pi)
            m=gpu(v.W[sl].toarray())-torch.log1p(bg/(bg+.001))
            actual=m.gather(1,y)
            logZ=(p*m.exp_()).sum(1,keepdim=True).log()
            batch.append(((actual-logZ)*ok).sum(1))
        scores.append(torch.stack([*batch,ok.sum(1)],1).cpu().numpy())
    x=np.concatenate(scores)
    return x[:,:2]*active,x[:,2],active

def benefits(t,d,j):
    path=out/'evidence'/t/f'{d}{j}.npz'
    if path.exists():
        with np.load(path) as f:return NS(**dict(f))
    path.parent.mkdir(exist_ok=True,parents=True)
    prev=ed.load(t,d,j-1);z=ed.load(t,d,j)
    assert np.array_equal(z['uid'],prev['uid']) and int(z['n'])==int(prev['n'])
    q=z['y']>=0;rows=z['row'][q]
    labels=np.where(z['t'][rows]>=prev['cut'],z['x'][rows],-1)
    past,n,ok=evidence(t,d,j-1,prev,rows,labels)
    future,_,now=evidence(t,d,j,z,rows,z['y'][q,None])
    pack=dict(uid=z['uid'][rows],past=past,n=n,use=ok&now&(n>0)[:,None],future=future)
    np.savez(path,**pack)
    print(t,d,j,len(rows),int(pack['use'].sum()),flush=True)
    return NS(**pack)
def summarize(t,d,j,b,tab):
    for k,name in enumerate(x for x in ed.domains[t] if x!=d):
        use=b.use[:,k]
        for state,i in [('any',use),('positive',use&(b.past[:,k]>0)),('nonpositive',use&(b.past[:,k]<=0))]:
            a=b.past[i,k];v=b.future[i,k]
            if len(a):
                tab.append([t,d,j,name,state,len(a),len(use),np.mean(a/b.n[i]),v.mean(),(v>0).mean(),
                            np.corrcoef(a/b.n[i],v)[0,1] if len(a)>2 else None])
def replay(t,d,j,b):
    folder,uid,truth,n=tr.cache(t,d,j)
    assert np.array_equal(uid,b.uid)
    src=[x for x in ed.domains[t] if x!=d]
    cache={}
    for k,name in enumerate(src):
        with np.load(folder/f'real{k}.npz') as v:
            cache[name]=NS(W=sp.csr_matrix((v['values'],v['index'],v['offset']),shape=(len(uid),n)),
                           X=v['features'],active=v['active'],mass=v['confidence'],pi=v['pi'])
    # Average log gain shrunk toward no information by a single pseudo-observation.
    B=b.past/(1+b.n[:,None])*b.use
    for s in ed.seeds:
        path=out/t/d/str(s)/f'{j}.npz'
        path.parent.mkdir(exist_ok=True,parents=True)
        if path.exists():continue
        with np.load(tr.Path('private/credit/cache')/t/str(s)/f'{d}5.npz') as f:order=list(f['names'])
        with np.load(ed.root/'rank'/t/d/str(s)/f'{j}.npz') as l:
            ix=np.lexsort((l['col'],-l['scores']),axis=1)
            col=np.take_along_axis(l['col'],ix,1)
            scores=np.take_along_axis(l['scores'].astype(float),ix,1)
            local=l['local']
        X=np.concatenate([np.broadcast_to(np.eye(2),(len(uid),2,2)),np.stack([cache[u].X for u in order],1)],2)
        g=.65*expit(X@tr.gate(t,d,s,order)-1.5)*np.column_stack([cache[u].active for u in order])
        A=np.empty((*col.shape,2))
        for k,u in enumerate(order):
            v=cache[u]
            obs=np.asarray(v.W[np.repeat(np.arange(len(uid)),col.shape[1]),col.ravel()]).reshape(col.shape)
            bg=v.mass[:,None]*v.pi[col]
            A[:,:,k]=g[:,k,None]*(obs-np.log1p(bg/(.001+bg)))
        y=np.where((col==truth[:,None]).any(1),(col==truth[:,None]).argmax(1),-1)
        p=NS(z=scores,col=col,y=y,base=local,A=A)
        r,W,v,_=tr.duel(p)
        full,lock=tr.switch(p)
        frozen=json.loads((tr.old/f'{t}_{d}_{s}_5.json').read_text())
        with np.load(tr.dest/t/d/str(s)/f'{j}.npz') as f:assert np.array_equal(f['long'],full)
        perm=B.copy();rng=np.random.default_rng(10841+s)
        for k in (0,1):
            for bin_ in (1,2,3):
                i=np.flatnonzero(b.use[:,k]&(np.minimum(3,b.n)==bin_))
                perm[i,k]=B[rng.permutation(i),k]
        idx=[src.index(x) for x in order]
        out_rank={}
        for label,L in [('real',B[:,idx]),('shuffle',perm[:,idx])]:
            p.A=A*(2*expit(L))[:,None,:]
            tr.duel(p)
            out_rank[label]=tr.switch(p)[0]
            go=tr.decision(L,r,W,v,frozen['q'])
            out_rank['protect' if label=='real' else 'random']=tr.replace(lock,full,r,go)
        np.savez(path,**out_rank)
if __name__=='__main__':
    tab=[]
    for t,ds in ed.domains.items():
        for d in ds:
            for j in (5,6):
                b=benefits(t,d,j)
                summarize(t,d,j,b,tab)
                replay(t,d,j,b)
    with (out/'benefit.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow('data domain period source group n total past_per_event next_gain next_positive correlation'.split())
        writer.writerows(tab)
