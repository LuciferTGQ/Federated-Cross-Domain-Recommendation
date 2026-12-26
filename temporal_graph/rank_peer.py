"""Bound the change of each challenger score after removing a single peer.
Gates, row weights and background stay fixed. No extra communication.
"""
import json,sys,time,gc
import numpy as np,scipy.sparse as sp
from pathlib import Path
import rank_data as rd, rank_path as rp
from renew_votes import matched_shuffle
from relation_edges import kernel
from rank_experiment import home
from trust_confirm import duel,decision,switch,replace,logits

dest=rd.root/'guard'
def graph(t,d,j,z,k,name,wrong):
    if j>=40:
        return sp.load_npz(rd.root/'kernels'/t/f'{d}{j}'/f'{"wrong" if wrong else "real"}{k}.npz')
    if j<=6 and not (j==5 and wrong and t=='amazon'):
        return sp.load_npz(rd.ed.directory(t,d,j)/f'{"wrong" if wrong else "real"}{k}.npz')
    src=rd.data(t,name,j)
    _,a,b=np.intersect1d(z['uid'],src['uid'],return_indices=True)
    H=rd.ed.matrix(src)
    if j==5:
        import renew_votes as rv
        seed=517+2018*100+rv.domains.index(d)*10+rv.domains.index(name)
    else:seed=15233+100*j+10*rd.ed.domains[t].index(d)+k
    K=kernel(H,b)
    K=(sp.diags(1/(.12+K.sum(1).A1))@K).tocsr()
    if wrong:
        shuffle=matched_shuffle(np.diff(H.indptr)[b],seed)
        K=K[shuffle][:,shuffle]
    P=sp.csr_matrix((np.ones(len(a),'f'),(a,np.arange(len(a)))),shape=(len(z['uid']),len(a)))
    return (P@K@P.T).tocsr().astype('f')
def compute(t,d,j,panels,wrong):
    folder=rd.root/'support'/t/d
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{j}_{int(wrong)}.npz'
    if path.exists():
        with np.load(path) as f:return [f[str(s)] for s in rd.ed.seeds]
    z=rd.data(t,d,j);u=z['row'][z['y']>=0]
    T=rd.tr.normalized(rd.ed.matrix(z))
    T2=T.multiply(T).tocsr()
    with np.load(Path('private/credit/cache')/t/'42'/f'{d}5.npz') as f:order=list(f['names'])
    loss=[np.zeros_like(p.z) for p in panels]
    for k,name in enumerate(a for a in rd.ed.domains[t] if a!=d):
        G=graph(t,d,j,z,k,name,wrong)
        marginal=G.sum(0).A1
        pi=np.asarray(T.T@marginal).ravel()/max(1.e-8,marginal.sum())
        A=G[u]
        conf=A.sum(1).A1
        q=order.index(name)
        for start in range(0,len(u),256):
            sl=slice(start,start+256)
            B=A[sl];V=B@T;V2=B.multiply(B)@T2
            row=np.repeat(np.arange(B.shape[0]),128)
            for p,cost in zip(panels,loss):
                col=p.col[sl]
                def grab(M):return np.asarray(M[row,col.ravel()]).reshape(col.shape)
                y=grab(V);s=np.sqrt(grab(V2)).clip(max=y)
                bg=conf[sl,None]*pi[col]
                g=(p.wgate if wrong else p.gate)[sl,q,None]
                raw=g*(np.log1p(y/(.001+bg))-np.log1p(bg/(.001+bg)))
                original=(p.wA if wrong else p.A)[sl,:,q]
                assert np.max(np.abs(raw-original))<1.e-4,(d,j,k,np.max(abs(raw-original)))
                cost[sl]+=g*np.log1p(s/(.001+bg+(y-s)))
    np.savez(path,**{str(s):a for s,a in zip(rd.ed.seeds,loss)})
    return loss
def uncertainty(E,loss):
    # Only support *added* by a new top-k is at risk. Removing a peer can
    # only lower the score of an incumbent, helping the challenger.
    add=loss*(E.inv<np.arange(loss.shape[1]))
    return np.cumsum(rp.matrix(add,E.order)-add,1)[E.row,E.k]/E.count
def process(t,d,j):
    path=dest/t;path.mkdir(parents=True,exist_ok=True)
    vals={s:path/str(s)/f'{d}{j}.npz' for s in rd.ed.seeds}
    if all(x.exists() for x in vals.values()):return
    start=time.time();panels=[rd.read(t,d,s,j) for s in rd.ed.seeds]
    ranks=[{} for p in panels]
    for wrong in (False,True):
        losses=compute(t,d,j,panels,wrong)
        for s,p,loss,R in zip(rd.ed.seeds,panels,losses,ranks):
            fit=json.loads((home/t/str(s)/('fit_4.json' if j>=40 else 'fit_5.json')).read_text())['personal']
            E=rp.construct(p,wrong)
            penalty=uncertainty(E,loss)
            stable=E.dm+E.dz-penalty
            pref=rp.predict(E,fit)
            trained=rp.policy(p,E,np.tanh(np.minimum(stable,pref)*.5))[0]
            recent=p.ctx[:,2]>0
            if wrong:
                from rank_experiment import legacy
                from types import SimpleNamespace as NS
                w=NS(**{**vars(p),'A':p.wA,'feature':p.wfeature,'gate':p.wgate})
                R['wrong_guard']=np.where(recent,trained,legacy(w,t,d,s,j)[0])
                continue
            with np.load(home/t/str(s)/f'{d}{j}.npz') as f:
                base=f['local'];ref=f['prefix'];plain=f['personal']
            robust=rp.policy(p,E,np.tanh(.5*stable))[0]
            R.update(robust=robust,both=trained,
                     active_only=np.where(recent,base,ref),
                     active_path=np.where(recent,plain,ref),
                     active_robust=np.where(recent,robust,ref),
                     guard=np.where(recent,trained,ref))
            # Mute every change for the whole slate whenever no recent evidence exists.
            R['robust_or_local']=np.where(recent,trained,base)
    for s,R in zip(rd.ed.seeds,ranks):
        vals[s].parent.mkdir(parents=True,exist_ok=True)
        np.savez(vals[s],**R)
    print(t,d,j,round(time.time()-start,1),flush=True)
if __name__=='__main__':
    for j in map(int,sys.argv[1:] or [5,6,7]):
        for t,ds in rd.ed.domains.items():
            if j>=40 and t!='amazon':continue
            for d in ds:process(t,d,j);gc.collect()
