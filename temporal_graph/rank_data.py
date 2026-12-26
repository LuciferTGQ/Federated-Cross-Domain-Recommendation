"""Historical train panels, held prospectively frozen policies and calendar panels."""
import numpy as np,json,sys,gc
from pathlib import Path
from types import SimpleNamespace as NS
from scipy.special import expit
import scipy.sparse as sp
import bridge_edges as ed, bridge_trust as tr
import rank_source as rs
from trust_cache import read as archived
from credit_data import dates,cut,origins
root=Path('private/rank')
def day(t,j):
    if j>=40:return cut(t,4)+(j-40)*90
    return cut(t,min(j,5))+max(0,j-5)*90
def data(t,d,j):
    if j==5:return ed.load(t,d,5)
    with np.load(root/'frames'/t/f'{d}{j}.npz') as f:return dict(f)
def source(t,d,j):
    z=data(t,d,j)
    return rs.make(t,d,j,z,z['row'][z['y']>=0])
def panel5(d,s,C,wrong):
    t='douban'
    path=ed.root/'trust'/'cache'/t/d/'5'
    with np.load(Path('private/credit/cache')/t/str(s)/f'{d}5.npz') as f:order=list(f['names'])
    param=tr.gate(t,d,s,order)
    M=np.zeros((*C.shape,2));X=np.zeros((len(C),2,len(param)));active=np.zeros((len(C),2),bool)
    for k in [0,1]:
        with np.load(path/f'{"wrong" if wrong else "real"}{k}.npz') as v:
            i=order.index(str(v['name']))
            W=sp.csr_matrix((v['values'],v['index'],v['offset']),shape=(len(C),len(v['pi'])))
            obs=np.asarray(W[np.repeat(np.arange(len(C)),C.shape[1]),C.ravel()]).reshape(C.shape)
            bg=v['confidence'][:,None]*v['pi'][C]
            M[:,:,i]=obs-np.log1p(bg/(.001+bg))
            active[:,i]=v['active'];X[:,i,i]=1;X[:,i,2:]=v['features']
    g=.65*expit(X@param-1.5)*active
    return M*g[:,None,:],X,g
def pack(t,d,j):
    dest=root/'input'/t;dest.mkdir(exist_ok=True,parents=True)
    paths={s:dest/f'{d}_{s}_{j}.npz' for s in ed.seeds}
    if all(p.is_file() for p in paths.values()):return
    z=data(t,d,j);q=z['y']>=0;r=z['row'][q]
    x=z['x'][r];days=z['t'][r];ok=x<z['n']
    age=z['cut']-days;length=ok.sum(1)
    ctx=np.column_stack((np.log1p(length),np.log1p(age[np.arange(len(r)),length-1]),np.log1p(((age<=90)&ok).sum(1))))
    if j!=5:bank=rs.make(t,d,j,z,r)
    for s,p in paths.items():
        if p.exists():continue
        if j==5:
            with np.load(ed.root/'rank'/t/d/str(s)/'5.npz') as v:
                idx=np.lexsort((v['col'],-v['scores']),1)
                col=np.take_along_axis(v['col'],idx,1)
                scores=np.take_along_axis(v['scores'].astype(float),idx,1)
                lab=col==z['y'][q,None]
                info=dict(z=scores,col=col,y=np.where(lab.any(1),lab.argmax(1),-1),uid=v['uid'],
                          base=v['local'],target_day=z['target_day'][q],all_n=len(q))
        else:
            with np.load(root/'local'/t/f'{d}_{s}_{j}.npz') as v:info=dict(v)
        assert np.array_equal(z['uid'][r],info['uid'])
        for w,name in [(False,''),(True,'w')]:
            arr=panel5(d,s,info['col'],w) if j==5 else bank.get(s,info['col'],w)
            info.update({name+k:b for k,b in zip(('A','feature','gate'),arr)})
        np.savez(p,ctx=ctx,**info)
    print(t,d,j,len(r),flush=True)
def read(t,d,s,j):
    if j<5 or (j==5 and t=='amazon'):
        p=archived(t,d,s,j)
        if j>3:
            with np.load(Path('private/trust/wrong')/f'{t}_{d}_{s}_{j}.npz') as f:
                p.wA=f['A'];p.wfeature=f['feature'];p.wgate=f['gate']
        if t=='amazon':
            with np.load(Path('private/renew/frames')/str(origins[t][j])/d/'data.npz') as f:
                p.target_day=f['target_day'][f['y']>=0]
        else:p.target_day=dates(t,d,j)[1]
        if j<=4:assert np.array_equal(p.target_day<day(t,j+1),p.prior)
    else:
        with np.load(root/'input'/t/f'{d}_{s}_{j}.npz') as f:p=NS(**dict(f))
    p.ctx=p.ctx[:,:3]
    return p
if __name__=='__main__':
    early='early' in sys.argv
    for t in (['amazon'] if early else ed.domains):
        for d in ed.domains[t]:
            for j in ([41,42,43] if early else ([5,6,7] if t=='douban' else [6,7])):
                if sys.argv[1]=='source':
                    if j>5:source(t,d,j);print(t,d,j,flush=True)
                elif sys.argv[1]=='pack':pack(t,d,j)
                gc.collect()
