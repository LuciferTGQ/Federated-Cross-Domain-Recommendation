"""Replay full retrieved slates. No restriction to hits for allocation or diagnostics."""
import json, sys, time, gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import credit_data as cd
from credit_model import write
root=Path('private/trust')
def path(t,d,s,j):return root/'input'/f'{t}_{d}_{s}_{j}.npz'
def read(t,d,s,j):
    with np.load(path(t,d,s,j)) as a:return SimpleNamespace(**dict(a))
def gather(path,cols,center=None):
    a=np.load(path,mmap_mode='r')
    out=np.empty((*cols.shape,*a.shape[2:]),dtype='f')
    for i in range(0,len(cols),96):
        sl=slice(i,i+96)
        b=np.array(a[sl]) if a.ndim==2 else a[sl]
        out[sl]=b[np.arange(len(b))[:,None],cols[sl]]
    if center is not None:out-=center[cols]
    return out
def user_context(seq,days,cut,items,cols):
    ok=seq<len(items)
    length=ok.sum(1)
    age=cut-days
    assert (length>0).all() and age[ok].min()>0
    gap=age[np.arange(len(seq)),length-1]
    # Prefix-only adoption and popularity, restricted to the same 32 representative days.
    step=length[:,None]-1-np.arange(seq.shape[1])
    use=ok&(step<32)
    hist=items[seq.clip(max=len(items)-1)]
    w=np.exp2(-step.clip(min=0)/2)*use
    recent=(hist*w[:,:,None]).sum(1)/w.sum(1,keepdims=True)
    mean=(hist*use[:,:,None]).sum(1)/use.sum(1,keepdims=True)
    spread=np.sqrt(((hist-mean[:,None,:])**2*use[:,:,None]).sum(1)/use.sum(1,keepdims=True))
    features=np.column_stack([np.log1p(use.sum(1)),np.log1p(gap),np.log1p(((age<=90)&use).sum(1)),
                              np.linalg.norm(recent-mean,axis=1),spread.mean(1)])
    distance=np.linalg.norm(items[cols]-recent[:,None],axis=2)
    return features,distance
def build(t,d,s,j):
    file=path(t,d,s,j)
    if file.is_file():return
    file.parent.mkdir(exist_ok=True,parents=True)
    start=time.time();p=cd.get(t,d,s,j)
    if t=='amazon':
        home=cd.select_seed(s);yr=cd.origins[t][j]
        v=cd.context(yr,d,'real')
        cfg=json.loads((home/(d+'_gate.json')).read_text())['gate']
        z=cd.load(yr,d)
        q=np.flatnonzero(z['y']>=0);row=z['row'][q]
        assert np.array_equal(z['uid'][row],p.uid)
        seq=z['x'][row];days=z['t'][row];cut=int(z['cut'])
        prior=Path('private/renew/history')/str(yr)/d/'prior.npz'
        items=np.load(prior)['item'][:,:3].astype(float)
        items=(items-items.mean(0))/items.std(0).clip(min=.05)
        train=Path('private/renew/train')/str(s)/str(yr)/d
        c=np.load(train/'query.npz')
        assert np.array_equal(c['q'],q)
        if not (train/'logits.npy').exists():
            raise FileNotFoundError(f'Run python temporal_graph/renew_restore.py {yr} {d} {s} --logits-only')
        neural=gather(train/'logits.npy',v.col,c['center'])
    else:
        v=cd.panel(t,d,s,j)
        assert np.array_equal(v.uid,p.uid)
        cfg=json.loads((cd.pool/t/(d+str(s)+'_risks.json')).read_text())['long']
        seq=np.load(cd.source/t/(d+str(j))/'q.npz')['x']
        days=cd.dates(t,d,j)[0];cut=cd.cut(t,j)
        home=Path('private/stability')/t
        items=np.load(home/'profiles'/f'{d}{j}.npz')['item'][:,:3].astype(float)
        neural=gather(home/str(s)/(d+str(j)+'.npy'),v.col)
        if j==5:neural-=gather(cd.source/t/(d+'5')/'time.npy',v.col)
        else:
            w=json.loads(Path('temporal_graph/flow/rhythm.json').read_text())[d]['forward']
            loc=Path('private/temporal_graph/flow')/f'{d}{j}'
            for a,b in [('readout',w[:5]),('time',w[5:])]:
                neural-=gather(loc/(a+'.npy'),v.col)@np.asarray(b,'f')
    u,distance=user_context(seq,days,cut,items,v.col)
    g=cd.fold_fit(v,p.uid) if j==3 else cd.apply(v,cfg)[1]
    msg=v.orig*g[:,None,:]
    assert np.allclose(msg[p.ix],p.A) and np.isfinite(neural).all()
    order=np.lexsort((v.col,-v.scores),axis=1)
    row=np.arange(len(order))[:,None]
    y=np.where(v.label>=0,(order==v.label[:,None]).argmax(1),-1)
    if j>=4:assert np.array_equal(y+1,np.where(p.base<=128,p.base,0))
    info=dict(z=v.scores[row,order].astype(float),col=v.col[row,order],A=msg[row,order],
              neural=neural[row,order],dist=distance[row,order].astype('f'),ctx=u,feature=v.x,gate=g,
              y=y,prior=p.prior,uid=p.uid,base=p.base,all_n=p.all_n,orig_ix=p.ix)
    tmp=file.with_suffix('.tmp.npz')
    np.savez(tmp,**info);tmp.replace(file)
    print(t,d,s,j,len(y),int(time.time()-start),flush=True)
if __name__=='__main__':
    for t in sys.argv[1:] or ['douban','amazon']:
        for d in cd.clients[t]:
            for s in cd.seeds:
                for j in (3,4,5):
                    build(t,d,s,j);gc.collect()
