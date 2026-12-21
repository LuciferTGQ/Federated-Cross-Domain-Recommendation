"""Replace only the source query vector, keeping source item centers and coefficients fixed."""
from profiles import *
def permutation(x,seed):
    rng=np.random.default_rng(seed)
    seq=np.lexsort((rng.random(x.shape[0]),np.diff(x.indptr)))
    p=np.empty_like(seq)
    for g in np.array_split(seq,len(seq)//32):
        g=rng.permutation(g)
        p[g]=np.roll(g,1)
    return p
def compare(s):
    xs={d:train_matrix(dataset(s,d)) for d in domains}
    vv={v:{d:view(x,v) for d,x in xs.items()} for v in views}
    a=np.load(target/str(s)/'profile-metrics.npz')
    r={}
    yr={}
    for v in views:
        for d,x in xs.items():
            folder_d=dataset(s,d)
            pos=np.loadtxt(folder_d/'test_data.txt',dtype=np.int64)[:,1]
            c=np.column_stack([pos,np.load(folder_d/'test_neg.npy')])
            w=read(f'weights-{s}')[d]['profiles'][str(v)]
            base=inputs(s,d,'test')[1]
            ext={t:0 for t in ['mean','shrink']}
            for j,g in enumerate(k for k in domains if k!=d):
                m=ItemEvidence(x,vv[v][g])
                z=m.z[permutation(xs[g],v+510)]
                dot=np.take_along_axis(z@m.sums.T,c,1)
                for t,kappa in [('mean',0),('shrink',m.kappa)]:
                    den=m.count[c]+kappa
                    ext[t]+=w[t][j]*(dot/den-.5*m.sq[c]/den**2)
            for k,y in ext.items():
                yr.setdefault(f'{k}-{v}',[]).append(metric(base+y))
    for k,vals in yr.items():
        b=np.stack(vals)
        r[k]=dict(misaligned=rnd(b.mean((0,1))),aligned_minus_misaligned=rnd((a[k]-b).mean((0,1))))
    return r
if __name__=='__main__':
    results={}
    for s in splits:
        results[s]=compare(s)
        for t in ['mean','shrink']:
            print(s,t,rnd(np.mean([results[s][f'{t}-{v}']['aligned_minus_misaligned'] for v in views],0)),flush=True)
    save('identity',results)
