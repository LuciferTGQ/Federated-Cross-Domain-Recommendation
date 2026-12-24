"""Amazon 2018 expanded. Sparse chronological evaluation with the original unfiltered first target."""
import sys,json,gc,time
import numpy as np
from pathlib import Path
import scipy.sparse as sp
from scipy.special import logsumexp
from scipy.optimize import minimize
from large_amazon import source
from pulse_data import traces
root=Path('private/amazon-expanded')
cache=Path('private/expanded-encoder');cache.mkdir(exist_ok=True)
export=Path('temporal_graph/flow')
names=['CDs_and_Vinyl','Books','Movies_and_TV']
cuts=[0,14610,16071,16801,17167]
def records(d,part):
    return [list(map(int,r.split())) for r in (root/d/(part+'_data.txt')).read_text().splitlines()]
def timeline(d):
    rows=records(d,'train')
    ts=json.loads((root/d/'train_days.json').read_text())
    hist={r[0]:list(zip(r[1:],a)) for r,a in zip(rows,ts)}
    ids=(root/'uids').read_bytes().splitlines()
    lookup={ids[u]:u for u in hist}
    catalog={i:k for k,i in enumerate((root/d/'catalog').read_bytes().splitlines())}
    late=hist.copy()
    for u,days,_ in source(d,lookup,lookup):
        more=[(catalog[i],t) for t,i in days if cuts[3]<=t<cuts[4] and i in catalog]
        if more:late[u]=(hist[u]+more)[-32:]
    assert all([i for i,t in late[r[0]]]==r[1:-1] for r in records(d,'test'))
    return hist,late,len(catalog)
def graph(hist,n,t,p):
    X=np.full((len(hist),32),-1,dtype='i');D=X.copy()
    for k,a in enumerate(hist):
        if a:X[k,:len(a)],D[k,:len(a)]=zip(*a)
    r,c=np.where(X>=0)
    item=X[r,c];age=t-D[r,c]
    h=sp.csr_matrix((np.ones(len(r),'f'),(r,item)),shape=(len(hist),n))
    sp.save_npz(p/'h.npz',h)
    count=h.sum(0).A1;deg=count.clip(min=1)
    length=h.sum(1).A1
    year=np.bincount(item,weights=np.exp2(-age/365),minlength=n)
    quarter=np.bincount(item,weights=np.exp2(-age/90),minlength=n)
    trend=np.log((year+2*year.sum()/len(r))/(count+2)/(year.sum()/len(r)))
    fast=np.log((quarter+2*quarter.sum()/len(r))/(count+2)/(quarter.sum()/len(r)))-trend
    v=traces(item,age,n)
    latest=np.full(len(hist),1000000)
    np.minimum.at(latest,r,age)
    def avg(w):return np.bincount(r,weights=w,minlength=len(hist))/length.clip(min=1)
    feat=np.column_stack([np.log1p(length),np.log1p(latest),avg(np.log1p(age)),avg(np.log(deg[item])),avg(np.log((year[item]-np.exp2(-age/365)+1)/(count[item]+1))),avg(age<=90)])
    ok=length>0
    feat=(feat-feat[ok].mean(0))/feat[ok].std(0).clip(min=.01)
    feat[~ok]=0
    np.savez(p/'style.npz',traces=v,style=feat.clip(-2.5,2.5).astype('f'),length=length)
    # Construct ordered edges in blocks. No dense item-item matrices.
    f=sp.csr_matrix((n,n),dtype='f');tau=f.copy()
    a,b=np.triu_indices(32,1)
    for start in range(0,len(X),4000):
        row,l=np.where(length[start:start+4000,None]>b)
        row+=start
        i=X[row,a[l]];k=X[row,b[l]]
        mass=1/(length[row]*np.sqrt(deg[i]*deg[k]))
        f+=sp.csr_matrix((mass,(i,k)),shape=(n,n))
        tau+=sp.csr_matrix(((mass*np.exp2(-(t-D[row,b[l]])/365)).astype('f'),(i,k)),shape=(n,n))
    m=sp.diags(deg**(-.5))@h.T
    g=(m@sp.diags(1/length.clip(min=1)-1/h.nnz)@m.T).tocsr()
    g.setdiag(0);g.eliminate_zeros()
    for name,z in zip(['f','tau','g'],[f,tau,g]):sp.save_npz(p/(name+'.npz'),z,compressed=False)
    return count,trend,fast,g,f,tau
def panel(d,j,data,N):
    t=cuts[j];p=cache/f'{d}{j}';p.mkdir(exist_ok=True)
    if (p/'done.json').exists():return
    hist=[[q for q in a if q[1]<t] for a in data.values()]
    uid=np.array(list(data))
    count,trend,fast,g,f,tau=graph(hist,N,t,p)
    idx=[];cand=[];y=[]
    if j<3:
        support=np.flatnonzero(count>0)
        rng=np.random.default_rng(503+j)
        for k,a in enumerate(data.values()):
            if not hist[k]:continue
            target=next((i for i,r in a if t<=r<cuts[j+1]),None)
            if target is None or count[target]==0:continue
            blocked=set([target]+[i for i,r in hist[k]])
            neg=[i for i in rng.choice(support,300,replace=False) if i not in blocked][:255]
            idx.append(k);cand.append([target]+neg)
        cand=np.array(cand,'i')
    else:
        part='test' if j==4 else 'valid'
        rows=records(d,part)
        lookup={u:k for k,u in enumerate(uid)}
        idx=[lookup[r[0]] for r in rows]
        cand=np.column_stack(([r[-1] for r in rows],np.load(root/d/(part+'_neg.npy')))).astype('i')
    n=len(idx)
    x=np.full((n,32),N,'i')
    for l,k in enumerate(idx):
        a=hist[k];x[l,:len(a)]=[i for i,r in a]
    pos=(x<N).sum(1)-1
    assert min(pos)>=0 and not (cand[:,:1]==x).any()
    q=sp.load_npz(p/'h.npz')[idx]
    last=x[np.arange(n),pos]
    np.savez(p/'queries.npz',uid=uid,ix=idx,x=x,pos=pos,c=cand,count=count,trend=trend,fast=fast)
    rank=np.lib.format.open_memmap(p/'rank.npy',mode='w+',dtype='f2',shape=(*cand.shape,9))
    for start in range(0,n,256):
        sl=slice(start,start+256)
        y=cand[sl]
        rank[sl,:,0]=np.log1p(count[y]);rank[sl,:,5]=trend[y];rank[sl,:,6]=fast[y]
        for a,k in [(g,1),(f,2),(tau,7)]:
            for G,col in [(q[sl]@a,k),(a[last[sl]],k+(2 if k<7 else 1))]:
                rank[sl,:,col]=np.log1p(100*np.take_along_axis(G.toarray(),y,axis=1))
    del rank
    meta=dict(domain=d,queries=n,items=N,cut=t,edges=int(f.nnz),events=int(count.sum()))
    (p/'done.json').write_text(json.dumps(meta))
    print(meta,flush=True)
def build():
    for d in names:
        if all((cache/f'{d}{j}'/'done.json').exists() for j in range(1,5)):continue
        old,new,n=timeline(d)
        for j in [1,2,3,4]:panel(d,j,new if j==4 else old,n);gc.collect()
        del new,old;gc.collect()
if __name__=='__main__':build()
