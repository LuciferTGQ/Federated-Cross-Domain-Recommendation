"""Read-only bridge to matched prequential retrieval and cross-domain message snapshots."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np,sys,time,json
from cover_risk import panel,train,apply,pool
from renew_transfer import context
from renew_history import load
from shift_drift import domains,dates,source,cut
from sparse_summary import seeds,metrics
root=Path('private/credit')
origins={'amazon':{3:2016,4:2017,5:2018},'douban':{3:2014,4:2015,5:2016}}
clients={'amazon':['CDs_and_Vinyl','Movies_and_TV','Books'],'douban':domains('douban')}
def runs(t):return seeds
def select_seed(s):
    import renew_transfer as rt
    rt.dest=Path('private/renew/rank') if s==42 else root/'rank'/str(s)
    return rt.dest
def path(t,d,s,j):return root/'cache'/t/str(s)/(d+str(j)+'.npz')
def get(t,d,s,j):
    with np.load(path(t,d,s,j)) as z:return SimpleNamespace(**dict(z))
def fold_fit(v,uid):
    # Out-of-fold predictions of the historical transfer head. The older local
    # calibration is inherited and is not an out-of-sample evaluation at j=3.
    rng=np.random.default_rng(401)
    ix=np.argsort(np.argsort(uid))
    fold=(rng.permutation(len(uid))%5)[ix]
    g=np.zeros_like(v.active,dtype=float)
    for k in range(5):
        use=fold!=k
        z=SimpleNamespace(**{a:getattr(v,a)[use] for a in ['label','scores','orig','x','active']})
        cfg=train(z,'orig',True,False)
        g[~use]=apply(v,cfg)[1][~use]
    return g
def prepare(t,d,s,j):
    f=path(t,d,s,j)
    if f.exists():return
    f.parent.mkdir(parents=True,exist_ok=True)
    year=origins[t][j]
    if t=='amazon':
        parent=select_seed(s)
        v=context(year,d,'real');w=context(year,d,'swap')
        z=load(year,d);q=np.flatnonzero(z['y']>=0)
        uid=z['uid'][z['row'][q]]
        past=z['target_day'][q] < {3:17167,4:17532,5:0}[j]
        cfg=json.loads((parent/(d+'_gate.json')).read_text())['gate']
        names=v.src
        extra=z['y'][q]>=z['n0'];all_n=len(z['y'])
        if j>3:
            src=parent/str(year)/d/'transfer.npz'
            with np.load(src) as r:archive=r['long'];mismatch=r['swap']
    else:
        v=panel(t,d,s,j);w=panel(t,d,s,j,True)
        uid=v.uid
        past=dates(t,d,j)[1]<cut(t,j+1) if j<5 else np.zeros(len(uid),bool)
        p=source/t/(d+str(j))
        names=list(np.load(p/'q.npz')['names']) if j<5 else list(np.load(p/'sources.npy'))
        cfg=json.loads((pool/t/(d+str(s)+'_risks.json')).read_text())['long']
        extra=np.zeros(len(uid),bool);all_n=len(uid)
        if j>3:
            with np.load(pool/t/(d+str(s)+'_slots.npz')) as r:
                archive=r[str(j)+'/long'][1];mismatch=r[str(j)+'/long_swap'][1]
    assert len(np.unique(uid))==len(uid)
    if j==3:assert past.all()
    # Arithmetic below is skipped for unchanged rows only. Delivery is a function
    # of local ranking and messages, never conditioned on true item membership.
    ix=np.flatnonzero((v.label>=0)&v.active.any(1))
    g=fold_fit(v,uid) if j==3 else apply(v,cfg)[1]
    a=v.orig[ix]*g[ix,None,:]
    b=w.orig[ix]*apply(w,cfg)[1][ix,None,:]
    Z=v.scores[ix].astype('d');items=v.col[ix];y=v.label[ix]
    def rank(z):
        target=z[np.arange(len(y)),y,None]
        return 1+((z>target)|((z==target)&(items<items[np.arange(len(y)),y,None]))).sum(1)
    base=np.zeros(len(uid),dtype='i')
    if j>3:
        base[:]=v.local[1]
        assert np.array_equal(base[ix],rank(Z))
        assert np.array_equal(archive[ix],rank(Z+a.sum(2)))
        assert np.array_equal(mismatch[ix],rank(Z+b.sum(2)))
        outside=np.ones(len(uid),bool);outside[ix]=False
        assert np.array_equal(archive[outside],base[outside])
    else:base[ix]=rank(Z)
    np.savez(f,uid=uid,prior=past,ix=ix,y=y,z=Z,col=items,base=base,A=a,B=b,features=v.x[ix],active=v.active[ix],
             swapped_features=w.x[ix],gate=g[ix],extra=extra,names=names,all_n=all_n)
    print(t,d,s,j,len(uid),len(ix),int(past.sum()),int(past[ix].sum()),flush=True)
if __name__=='__main__':
    for t in sys.argv[1:] or list(clients):
        for d in clients[t]:
            for s in runs(t):
                for j in [3,4,5]:prepare(t,d,s,j)
