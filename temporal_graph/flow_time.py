"""Timestamped ordered transitions and smoothed activity, from the snapshot only."""
from flow_data import *
def build_time(d,j):
    p=flow/f'{d}{j}';q=np.load(p/'panel.npz')
    if (p/'season.json').exists():return
    t=times[j]
    a=rolling(d) if j==4 else train[d]
    histories=[[r for r in h if r[1]<t] for h in a.values()]
    n=int((root/d/'num_items.txt').read_text())
    X=np.full((len(histories),16),-1,dtype='i')
    date=np.zeros_like(X)
    for i,h in enumerate(histories):
        if h:X[i,:len(h)],date[i,:len(h)]=zip(*h)
    who,k=np.where(X>=0);it=X[who,k]
    L=(X>=0).sum(1)
    deg=np.bincount(it,minlength=n).astype('f')
    age=t-date[who,k]
    def activity(period):
        return np.bincount(it,weights=np.exp2(-age/period),minlength=n)
    year=activity(365)
    quarter=activity(90)
    u,v=np.triu_indices(16,1)
    row,b=np.where(L[:,None]>v[None,:])
    src,dst=X[row,u[b]],X[row,v[b]]
    delta=t-date[row,v[b]]
    # Shrink toward a common prior; retain some support for older transitions.
    ratio=(year+2*year.sum()/deg.sum())/(deg+2)
    fast=(quarter+2*quarter.sum()/deg.sum())/(deg+2)
    trend=np.log(ratio/(year.sum()/deg.sum()))
    burst=np.log(fast/(quarter.sum()/deg.sum()))-trend
    val=np.exp2(-delta/365)/(L[row]*np.sqrt(deg[src]*deg[dst]))
    F=sp.csr_matrix((val.astype('f'),(src,dst)),shape=(n,n))
    for z,name in [(F,'recent'),(F.T,'return')]:
        z=shrink(z.copy(),96)
        z=sp.diags(1/z.sum(1).A1.clip(min=1e-7))@z
        sp.save_npz(p/(name+'.npz'),z)
    x=q['x'];i,k=np.where(x<n)
    h=sp.csr_matrix((np.ones(len(i),'f'),(i,x[i,k])),shape=(len(x),n))
    last=x[np.arange(len(x)),q['pos']];c=q['c']
    y=np.lib.format.open_memmap(p/'time.npy','w+',dtype='f2',shape=(len(x),c.shape[1] if j<3 else n,4))
    for i in range(0,len(x),128):
        sl=slice(i,i+128)
        y[sl,:,0]=trend[c[sl]] if j<3 else trend
        y[sl,:,1]=burst[c[sl]] if j<3 else burst
        for z,s in enumerate([h[sl]@F,F[last[sl]]],2):
            ar=s.toarray()
            y[sl,:,z]=np.log1p(100*(np.take_along_axis(ar,c[sl],axis=1) if j<3 else ar))
    del y
    (p/'season.json').write_text(json.dumps(dict(items=n,users=len(x),day=t)))
    print(d,j,n,len(x),flush=True)
if __name__=='__main__':
    for d in dom:
        for j in range(1,5):build_time(d,j);gc.collect()
