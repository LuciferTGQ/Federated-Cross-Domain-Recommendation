"""Train-period prefix evidence for a graph readout. Does not use model checkpoints."""
from pathlib import Path
import numpy as np, scipy.sparse as sp,json,os
corp=os.environ.get('SEQ_CORPUS','douban')
assert corp in ['douban','shop','amazon3']
dom,root,cut,end= {
'douban':(['Book','Movie','Music'],'douban-seq',15706,16071),
'shop':(['Electronics','Appliances','Computers'],'shop-seq',14*86400,21*86400),
'amazon3':(['CDs_and_Vinyl','Books','Movies_and_TV'],'amazon-chronological',16071,16801)}[corp]
root=Path('private')/root
base=Path('private/temporal_graph')
if corp!='douban':base=base/corp
out=base/'transfer'
out.mkdir(exist_ok=True)
def read(d,s):
    return [list(map(int,r.split())) for r in (root/d/(s+'_data.txt')).read_text().splitlines()]
rows={d:read(d,'train') for d in dom}
idmap={u:i for i,u in enumerate(sorted({r[0] for v in rows.values() for r in v}))}
def histories(d):
    ts=json.loads((root/d/('train_seconds.json' if corp=='shop' else 'train_days.json')).read_text())
    return {idmap[r[0]]:list(zip(r[1:],[t for t in a if t<end],strict=True)) for r,a in zip(rows[d],ts)}
ev={d:histories(d) for d in dom}
def matrix(d,t):
    u,i,s=map(np.array,zip(*[(u,i,s) for u,seq in ev[d].items() for i,s in seq if s<t]))
    scale=365 if corp!='shop' else 7*86400
    shape=(len(idmap),int((root/d/'num_items.txt').read_text()))
    def mat(w):return sp.csr_matrix((np.array(w,'f'),(u,i)),shape=shape)
    return mat(np.ones(len(i))),mat(np.exp2(-(t-s)/scale))
def queries(d,m,part):
    if part!='train':
        r=read(d,part)
        users=np.array([idmap[x[0]] for x in r])
        c=np.column_stack(([x[-1] for x in r],np.load(root/d/(part+'_neg.npy'))))
        return users,[x[1:-1] for x in r],c
    rng=np.random.default_rng(841)
    warm=m.getnnz(axis=0)>0
    uids=[];hist=[];panel=[]
    for u,events in ev[d].items():
        h=[i for i,s in events if s<cut]
        label=next((i for i,s in events if s>=cut),None)
        if len(h)<2 or label is None or not warm[label]:continue
        mask=warm.copy();mask[h+[label]]=False
        c=rng.choice(np.flatnonzero(mask),127,replace=False)
        uids.append(u);hist.append(h);panel.append([label,*c])
    return np.array(uids),hist,np.array(panel)
def gather(a,c):
    return np.take_along_axis(a.toarray(),c,1)
def operators(d,h,t):
    freq=h.sum(0).A1
    n=h.shape[1]
    deg=np.maximum(freq,1)
    count=h.sum(1).A1.clip(min=1)
    # Local co-consumption, same normalization as the item hypergraph off-diagonal.
    m=sp.diags(deg**(-.5))@h.T
    g=(m@sp.diags(1/count-1/h.nnz)@m.T).tocsr()
    g.setdiag(0);g.eliminate_zeros()
    # Item order confined to completed histories before the snapshot.
    edges=[(i,j,1/(len(a)*np.sqrt(deg[i]*deg[j]))) for v in ev[d].values()
           for a in [[i for i,s in v if s<t]] for k,i in enumerate(a) for j in a[k+1:]]
    ii,jj,w=zip(*edges)
    fwd=sp.csr_matrix((np.array(w,'f'),(ii,jj)),shape=(n,n))
    del edges,ii,jj,w
    return g,fwd
def build(d,t,part,H,R):
    dest=out/(d+'_'+part+'_signals.npy')
    if dest.exists():return
    h=H[d];freq=h.sum(0).A1
    recent=R[d].sum(0).A1
    n=h.shape[1]
    us,hist,c=queries(d,h,part)
    print(d,part,len(us),flush=True)
    tmp=dest.with_suffix('.partial')
    data=np.lib.format.open_memmap(tmp,'w+',dtype='float16',shape=(*c.shape,11))
    data[:,:,0]=np.log1p(freq[c])
    data[:,:,1]=np.log((recent[c]+1)/(freq[c]+2))
    g,fwd=operators(d,h,t)
    def batches():
        for i in range(0,len(us),128):yield slice(i,i+128)
    for ix in batches():
        hq=hist[ix]
        x=sp.csr_matrix((np.ones(sum(map(len,hq)),'f'),np.concatenate(hq),np.cumsum([0]+list(map(len,hq)))),shape=(len(hq),n))
        data[ix,:,2]=np.log1p(100*gather(x@g,c[ix]))
        data[ix,:,3]=np.log1p(100*gather(x@fwd,c[ix]))
        last=[a[-1] for a in hq]
        data[ix,:,4]=np.log1p(100*gather(g[last],c[ix]))
        data[ix,:,5]=np.log1p(100*gather(fwd[last],c[ix]))
    del g,m,fwd
    # For each external domain send overlap-neighbor weights, never item IDs.
    for z,s in enumerate(k for k in dom if k!=d):
        a=H[s]
        v=1/np.sqrt(a.sum(0).A1.clip(min=1))
        q=sp.diags(1/np.sqrt(a.sum(1).A1.clip(min=1)))@a
        q=q.tocsr()
        for ix in batches():
            e=q[us[ix]]@sp.diags(v)@q.T
            e=e.tocsr()
            row=np.repeat(np.arange(e.shape[0]),np.diff(e.indptr))
            e.data[e.indices==us[ix][row]]=0
            e.eliminate_zeros()
            degree=e.sum(1).A1.clip(min=1e-6)
            e=sp.diags(1/degree)@e
            b=gather(e@h,c[ix])
            data[ix,:,6+2*z]=np.log1p(100*b)
            data[ix,:,7+2*z]=np.log1p(100*gather(e@R[d],c[ix]))
    data[:,:,10]=np.minimum(data[:,:,6],data[:,:,8])
    data.flush()
    del data
    tmp.replace(dest)
if __name__=='__main__':
    for t,parts in [(cut,['train']),(end,['valid','test'])]:
        H={};R={}
        for d in dom:H[d],R[d]=matrix(d,t)
        for d in dom:
            for part in parts:build(d,t,part,H,R)
