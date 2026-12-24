"""A calendar of per-item interaction rates at multiple lags. Only completed events enter."""
from flow_data import *
def traces(item,age,n):
    # Age counts at different half-lives; do not rescale with a future cutoff.
    deg=np.bincount(item,minlength=n)
    parts=[]
    for scale in (7,30,90,180,365,730,1460):
        mass=np.bincount(item,weights=np.exp2(-age/scale),minlength=n)
        parts.append(np.log1p(mass))
    latest=np.full(n,5000)
    np.minimum.at(latest,item,age)
    parts.extend([np.log1p(deg),np.log1p(latest),np.log1p(np.bincount(item,weights=age,minlength=n)/deg.clip(min=1))])
    x=np.stack(parts,1)
    active=deg>0
    x=(x-x[active].mean(0))/x[active].std(0).clip(min=.01)
    x[~active]=0
    return x.clip(-5,5).astype('f')
if __name__=='__main__':
    for d in dom:
        for j in range(1,5):
            p=flow/f'{d}{j}'
            t=times[j]
            h=rolling(d) if j==4 else train[d]
            item,age=np.array([(i,t-r) for a in h.values() for i,r in a if r<t]).T
            n=int((root/d/'num_items.txt').read_text())
            np.save(p/'traces.npy',traces(item,age,n))
        print(d,flush=True)
