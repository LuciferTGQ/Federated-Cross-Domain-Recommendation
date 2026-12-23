"""Matched-count and same-incidence controls. Graph-only interventions, frozen queries."""
from prefix_panel import *
import time,gc,sys
from sparse_summary import metrics,seeds
work=base/'refresh'
dest=Path('temporal_graph/refresh')
dest.mkdir(exist_ok=True)
cfg=json.loads((out/'readout.json').read_text())
if corp=='amazon3':cfg.update(json.loads(Path('temporal_graph/routing/amazon3_training.json').read_text()))
train=ev.copy()
def rolling(d):
    return {int(u):[(i,t) for i,t in a] for u,a in json.loads((base/'route'/f'{d}_rolling.json').read_text()).items()}
def incidence(d,hist):
    n=int((root/d/'num_items.txt').read_text())
    x=np.full((len(hist),16),-1,dtype='i')
    for k,a in enumerate(hist.values()):x[k,:len(a)]=[q[0] for q in a]
    l=(x>=0).sum(1)
    i,j=np.where(x>=0)
    h=sp.csr_matrix((np.ones(len(i),'f'),(i,x[i,j])),shape=(len(x),n))
    deg=h.sum(0).A1.clip(min=1)
    m=sp.diags(deg**-.5)@h.T
    g=(m@sp.diags(1/l-1/h.nnz)@m.T).tocsr()
    g.setdiag(0);g.eliminate_zeros()
    # Vectorized equivalent of prefix_panel.operators, retain only earlier-later pairs.
    a,b=np.triu_indices(16,1)
    p,k=np.where(l[:,None]>b[None,:])
    i=x[p,a[k]];j=x[p,b[k]]
    f=sp.csr_matrix(((1/(l[p]*np.sqrt(deg[i]*deg[j]))).astype('f'),(i,j)),shape=(n,n))
    return h,g,f
def panel(d,part):
    us,hist,c=queries(d,None,part)
    n=int((root/d/'num_items.txt').read_text())
    q=sp.csr_matrix((np.ones(sum(map(len,hist)),'f'),np.concatenate(hist),np.cumsum([0]+list(map(len,hist)))),shape=(len(hist),n))
    last=np.array([a[-1] for a in hist])
    z=[np.load(work/f'{d}_{s}_{part}.npy',mmap_mode='r') for s in seeds]
    return us,q,last,c,z
def scales(kind):
    tag='silent' if corp=='douban' else 'localStream'
    return np.array([cfg[tag+str(s)][kind]['alpha'] for s in seeds],'f')[:,None,None]
def signal(v):
    return np.log1p(v*100).astype('f2').astype('f')
def weights(d,kind='direction'):
    return np.array(json.loads((out/'weights.json').read_text())[d][kind],'f')
def batch_scores(q,last,z,ix,g,f,freq,w,kind='direction',sym=False):
    term=np.log1p(freq).astype('f2').astype('f')*w[0]
    term=term+signal((q[ix]@g).toarray())*w[2]
    if kind=='direction':
        term+=signal((q[ix]@f).toarray())*w[3]
        term+=signal(g[last[ix]].toarray())*w[4]
        term+=signal(f[last[ix]].toarray())*w[5]
    score=np.stack([s[ix] for s in z])+scales(kind)*term
    i,j=q[ix].nonzero();score[:,i,j]=-np.inf
    return score
def ranks(score,cols):
    v=np.take_along_axis(score,cols[None,:,:],axis=2)
    return np.stack([1+(v[:,:,1:]>v[:,:,:1]).sum(2),1+(score>v[:,:,:1]).sum(2)])
def equal(d):
    start=time.time()
    old=train[d];new=rolling(d)
    assert list(old)==list(new)
    pool={u:sorted(set(old[u]+new[u]),key=lambda p:p[1]) for u in old}
    fixed={u:a[-len(old[u]):] for u,a in pool.items()}
    assert all(len(old[u])==len(fixed[u])<=len(new[u]) and pool[u][-16:]==new[u] for u in old)
    us,q,last,c,z=panel(d,'test')
    w=weights(d)
    obs={}
    def compute(name,hist,extra=False):
        h,g,f=incidence(d,hist)
        freq=h.sum(0).A1
        funcs={name:(g,f,freq)}
        if extra:
            funcs[name+'Sym']=(g,(f+f.T)*.5,freq)
            if name!='old':funcs[name+'OldPop']=(g,f,oldfreq)
        for key,(G,F,D) in funcs.items():
            v=[]
            for i in range(0,len(us),96):
                sl=slice(i,i+96)
                v.append(ranks(batch_scores(q,last,z,sl,G,F,D,w),c[sl]))
            obs[key]=np.concatenate(v,2)
        return freq
    oldfreq=compute('old',old,True)
    compute('fixed',fixed,True)
    compute('roll',new,True)
    for seed in seeds:
        rng=np.random.default_rng(seed)
        mixed={u:[a[i] for i in sorted(rng.choice(len(a),len(old[u]),replace=False))] if len(a)>len(old[u]) else a for u,a in pool.items()}
        compute('mix'+str(seed),mixed)
        shuffled={u:rng.permutation(a).tolist() for u,a in new.items()}
        compute('shuffle'+str(seed),shuffled)
    counts={k:sum(map(len,hist.values())) for k,hist in [('old',old),('fixed',fixed),('roll',new),('union',pool)]}
    counts['affected']=sum(old[u]!=new[u] for u in old)
    counts['new_in_roll']=sum(t>=end for a in new.values() for i,t in a)
    counts['replaced']=counts['union']-counts['roll']
    counts['seconds']=time.time()-start
    (work/f'{d}_counts.json').write_text(json.dumps(counts))
    np.savez(work/f'{d}_equal.npz',u=us,**obs)
    print(d,counts,{k:np.round((100/v).mean((1,2)),3).tolist() for k,v in obs.items() if k in ['old','fixed','roll','rollSym']},flush=True)
if __name__=='__main__':
    for d in dom:equal(d);gc.collect()
