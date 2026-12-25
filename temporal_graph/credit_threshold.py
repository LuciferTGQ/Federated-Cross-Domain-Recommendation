"""Does a message need to clear both the local margin and a noise floor, or their sum?
Keep membership and all other comparisons unchanged. Historical cutoff only.
"""
from credit_placebo import setup, votes, N
from credit_policy import *
dest=root/'threshold'
arms=('guard_long','test_long','guard','test_smooth')
def thresholds(t,d,s,j):
    v=get(t,d,s,j-1)
    weights=smooth(gains(v,True))
    with np.load(root/'null'/t/str(s)/(d+str(j-1)+'.npz')) as f:
        noise=f['noise']
    def q(b):return np.quantile((noise@b).max(1),.90)
    return weights[0],weights[1],q(np.ones(2)),q(weights[1])
def compare(p,local,a,b,q):
    """Both use the very same ten. If blocked, insert the local winner at rank one
    only if still admitted, shifting only items it passes. Item ties follow the local ID."""
    row=np.arange(len(local))
    top=local_top(p.z+a,p.col)
    scores=np.take_along_axis(p.z+b,top,axis=1)
    ids=np.take_along_axis(p.col,top,axis=1)
    order=np.take_along_axis(top,np.lexsort((ids,-scores),axis=1),axis=1)
    winner=order[:,0]
    evidence=b[row,winner]-b[row,local]
    # Additive rule, identical to guard_long/guard, including possible intermediate moves.
    bonus=b.copy();bonus[row,local]+=q
    protected=deploy(p,a,bonus)
    # Two separately required conditions. A challenger already won under the combined
    # score so it only needs to clear q. If not, keep the incumbent at the front.
    keep=(evidence<=q)&(winner!=local)
    frozen=b.copy()
    frozen[row[keep],local[keep]]+=np.ptp(p.z[keep]+b[keep],axis=1)+1
    result=deploy(p,a,frozen)
    return protected,result
def run(t,d,j,rng):
    f=dest/f'{t}_{d}_{j}_placebo.npz'
    if f.exists():return np.load(f)['values']
    src,blocks=setup(t,d,j)
    panels=[get(t,d,s,j) for s in runs(t)]
    pars=[thresholds(t,d,s,j) for s in runs(t)]
    first=[local_top(p.z,p.col)[:,0] for p in panels]
    gains_all=[]
    for rep in range(N+1):
        donors=[]
        for sets in blocks:
            idx=np.arange(len(panels[0].uid))
            if rep:
                for ix in sets:idx[ix]=rng.permutation(ix)
            donors.append(idx)
        scores=[]
        for i,p in enumerate(panels):
            if rep:
                x=np.stack([votes(src[k],donors[k][p.ix],p.col) for k in range(2)],axis=2)*p.gate[:,None,:]
            else:x=p.A
            a,b,q1,q2=pars[i]
            z=x.sum(2)
            res=compare(p,first[i],z,z,q1)+compare(p,first[i],x@a,x@b,q2)
            if not rep:
                name=f'{t}_{d}_{runs(t)[i]}_{j}.npz'
                with np.load(guard/name) as r:
                    assert np.array_equal(res[0],r['guard_long']) and np.array_equal(res[2],r['guard'])
                    assert np.array_equal(res[0]<=10,res[1]<=10) and np.array_equal(res[2]<=10,res[3]<=10)
                np.savez(dest/name,test_long=res[1],test_smooth=res[3])
            scores.append([(metrics(r[p.ix])-metrics(p.base[p.ix])).sum(0)/len(r) for r in res])
        gains_all.append(np.mean(scores,0))
    result=np.stack(gains_all)
    np.savez(f,values=result)
    print(t,d,j,'complete',flush=True)
    return result
if __name__=='__main__':
    from credit_placebo import summarize
    summarize(list(clients),dest,arms,run)
