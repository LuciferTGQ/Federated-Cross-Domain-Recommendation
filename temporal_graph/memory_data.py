"""Two ordered prefix segments, each carrying a sparse vector of successor activation."""
from flow_data import *
from readout import fit
def make(d,j):
    p=flow/f'{d}{j}'
    if (p/'memory_manifest.json').exists():return
    t=times[j]
    hist=rolling(d) if j==4 else {u:[r for r in a if r[1]<t] for u,a in train[d].items()}
    h,g,f=incidence(d,{u:a for u,a in hist.items() if a})
    q=np.load(p/'panel.npz')
    msgs=np.load(p/'message.npz')
    x=q['x'];n=h.shape[1];c=q['c']
    i,k=np.where(x<n)
    length=q['pos']+1
    late=k>=length[i]//2
    r=sp.csr_matrix((late.astype('f'),(i,x[i,k])),shape=(len(x),n))
    vals=msgs['v'];proto=msgs['proto'];degree=h.sum(0).A1
    # Sum of leave-self-out source support for target prefix items.
    support=8*(vals[i]*proto[x[i,k]]).sum(2)-8*(vals[i]**2).sum(2)/np.sqrt(degree[x[i,k],None]+4)
    evidence=np.zeros((*x.shape,2),'f')
    evidence[i,k]=np.clip(support,-3,3)
    np.save(p/'support.npy',evidence)
    grid=np.lib.format.open_memmap(p/'memory.npy','w+',dtype='f2',shape=(len(x),c.shape[1] if j<3 else n,2))
    for l in range(0,len(x),128):
        sl=slice(l,l+128)
        for a,m in enumerate([r[sl]@f,r[sl]@f.T]):
            z=m.toarray()
            grid[sl,:,a]=100*(np.take_along_axis(z,c[sl],1) if j<3 else z)
    del grid
    (p/'memory_manifest.json').write_text(json.dumps(dict(day=t,events=int(h.sum()))))
def reg(d):
    p=flow/f'{d}2'
    # Original 2013 candidate logit offset, with two age and two recent-path features.
    x=np.concatenate([np.load(p/'readout.npy'),np.load(p/'time.npy')],-1).astype('f')
    return fit(x).tolist()
if __name__=='__main__':
    params={}
    for d in dom:
        for j in range(1,5):make(d,j);gc.collect()
        params[d]=reg(d);print(d,np.round(params[d],3),flush=True)
    (export/'calendar.json').write_text(json.dumps(params,indent=1))
