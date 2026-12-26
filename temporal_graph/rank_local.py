"""Apply the frozen eight-epoch Amazon and bridge Douban scorers to later histories.
No current-outcome tuning. By default keep top 128 for policies plus exact catalog rank.
"""
import sys,time,json,gc
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np,scipy.sparse as sp
import torch
import bridge_edges as ed, bridge_eval as ev, bridge_stats as st
from bridge_model import gpu,rb,frame,round_cooling
from cover_mbg_data import lookup
from credit_data import select_seed

home=Path('private/rank')
def build(t,d,j):
    with np.load(home/'frames'/t/f'{d}{j}.npz') as f:z=dict(f)
    h=ed.matrix(z);n=h.shape[1]
    path=home/'lookup'/t/f'{d}{j}.npz'
    if j==6:
        with np.load(ed.directory(t,d,6)/'lookup.npz') as f:
            a,v=f['a'],f['v']
    elif path.exists():
        with np.load(path) as f:a,v=f['a'],f['v']
    else:
        x=z['x'];r,c=np.where(x<n)
        a,v=lookup(sp.csr_matrix((np.ones(len(r),'f'),(r,x[r,c])),shape=h.shape))
        path.parent.mkdir(exist_ok=True,parents=True);np.savez(path,a=a,v=v)
    return NS(t=t,domain=d,n=n,j=j,z=z,h=h,gids=gpu(z['uid']),graph=frame(h,3),
            lookup=[None,(gpu(a),gpu(v))],x=gpu(z['x']).long(),last=gpu(z['length']).long()-1)
def predictor(b,s,u):
    d=b.domain
    if b.t=='amazon':
        ckpt=Path('private/renew/train')/str(s)/('2017' if b.j>=40 else '2018')/d/'last.pt'
        layer=rb.make(b,'recent',True)
        layer.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True)['model'])
        layer.eval();F=layer.encode(b.graph)
        def raw(ids):
            x=b.x[ids];hid=layer.predict(x,ids,F)
            return layer.logits(hid,x,torch.arange(len(x),device='cuda'),b.last[ids],1)
        q=np.random.default_rng(17).permutation(len(b.x))[:2048]
        mu=sum(raw(gpu(v).long()).sum(0) for v in np.array_split(q,16))/len(q)
        cfg=json.loads((select_seed(s)/f'{d}.json').read_text())['local']
        return gpu(np.array(cfg['params'],'f')),lambda sl,G:raw(gpu(u[sl]).long())-mu
    layer=ev.read_net(b,s,'local')
    v=ev.prepare(layer,b,u,dict(local=('off',None)))['local']
    cfg=json.loads((ev.home('douban',d,s)/'params.json').read_text())['blend']
    return gpu(np.array(cfg['params'],'f')),lambda sl,G:ev.raw(v,G,sl)-v.mean
@torch.no_grad()
def run(t,d,j,width=128,sub='local',factory=build):
    dest=home/sub/t
    dest.mkdir(exist_ok=True,parents=True)
    jobs={s:dest/f'{d}_{s}_{j}.npz' for s in ed.seeds if not (dest/f'{d}_{s}_{j}.npz').exists()}
    if not jobs:return
    start=time.time();b=factory(t,d,j);z=b.z
    model=st.make(z)
    ok=z['y']>=0;u=z['row'][ok];y=gpu(z['y'][ok]).long()
    jobs={s:(path,*predictor(b,s,u),[],[],[]) for s,path in jobs.items()}
    items=torch.arange(b.n,device='cuda')
    for a in range(0,len(u),128):
        sl=slice(a,a+128);q=u[sl]
        blocks={s:[] for s in jobs}
        for section,k,v in st._blocks(model,q):
            if k==4:knn=gpu(v)
            else:
                trans=gpu(v)
                for s,(_,w,*rest) in jobs.items():blocks[s].append(knn*w[4]+trans*w[5])
        G=ev.votes(b,q) if t=='douban' else None
        seen=b.h[q].tocoo();row=gpu(seen.row).long();col=gpu(seen.col).long()
        for s,(path,w,raw,R,Z,C) in jobs.items():
            L=torch.cat(blocks[s])+gpu(model.F)@w[:4]+raw(sl,G)*w[6]
            L[row,col]=-torch.inf
            ref=L.gather(1,y[sl,None])
            assert torch.isfinite(ref).all()
            r=1+((L>ref)|((L==ref)&(items<y[sl,None]))).sum(1)
            top,order=L.topk(width)
            R.append(r.cpu().numpy());Z.append(top.cpu().numpy());C.append(order.cpu().numpy().astype('i'))
    for s,(path,w,raw,R,Z,C) in jobs.items():
        scores=np.vstack(Z).astype(float);col=np.vstack(C)
        order=np.lexsort((col,-scores),axis=1)
        scores=np.take_along_axis(scores,order,1);col=np.take_along_axis(col,order,1)
        truth=col==z['y'][ok,None]
        label=np.where(truth.any(1),truth.argmax(1),-1);base=np.concatenate(R)
        assert np.array_equal(np.where(base<=width,base,0),label+1)
        np.savez(path.with_suffix('.part.npz'),uid=z['uid'][u],z=scores,col=col,y=label,base=base,
                 target_day=z['target_day'][ok],all_n=len(ok))
        path.with_suffix('.part.npz').replace(path)
    print(t,d,j,len(u),round(time.time()-start,1),flush=True)
if __name__=='__main__':
    early='early' in sys.argv
    for t in (['amazon'] if early else (sys.argv[1:] or ed.domains)):
        for d in ed.domains[t]:
            for j in ((41,42,43) if early else (6,7)):
                round_cooling.cool();run(t,d,j);gc.collect();torch.cuda.empty_cache()
