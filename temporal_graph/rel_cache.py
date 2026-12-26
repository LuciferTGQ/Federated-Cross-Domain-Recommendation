"""Frozen, causal HCDR features. Do not refit the graph encoder at a forecast."""
import sys,time,gc,json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F
import rank_data as rd,rank_local as rl,rank_pool as pool,rank_peer as risk
import bridge_model as bm,bridge_edges as ed
from rank_data import root
from bridge_model import gpu,rb,round_cooling
home=Path('private/reliable')
dev={'amazon':[41,42,43,6,7],'douban':[5,6,7,8]}
future={'amazon':[21,22],'douban':[9,10,11]}
def available(t,d,j):
    return not (t=='douban' and d=='Movie' and j>=10)
def out(t,d,j,s):return home/'panels'/t/f'{d}_{j}_{s}.npz'
def graphpair(t,d,j,z,k,name):
    if j in (5,6,41,42,43):
        return [risk.graph(t,d,j,z,k,name,bool(w)) for w in (0,1)]
    src=rd.data(t,name,j)
    _,a,b=np.intersect1d(z['uid'],src['uid'],return_indices=True)
    perm=risk.matched_shuffle(np.diff(src['offset'])[b],15233+100*j+10*ed.domains[t].index(d)+k)
    return [W for _,W in rd.rs._graphs(t,d,j,k,name,z,src,a,b,perm)]
def memory(graphs,u,states):
    vec=[];mass=[];eff=[]
    for g in graphs:
        A=g[u];norm=np.asarray(A.sum(1)).ravel()
        avg=(g.sum(0).A1@states)/max(g.sum(),1e-8)
        count=norm**2/(A.multiply(A).sum(1).A1+1.e-10)
        V=(A@states)-norm[:,None]*avg
        vec.append(V/np.linalg.norm(V,axis=1,keepdims=True).clip(min=1.e-6))
        mass.append(norm/(norm+.15)*np.sqrt(count/(count+2.)))
        eff.append(count)
    strength=np.stack(mass,1)
    v=sum(V*m[:,None] for V,m in zip(vec,mass))
    v/=np.linalg.norm(v,axis=1,keepdims=True).clip(min=1e-6)
    return v*strength.max(1)[:,None],np.column_stack((strength, np.log1p(sum(eff)),(vec[0]*vec[1]).sum(1)))
def weights(t,d,s,j,b):
    if t=='amazon':
        m=rb.make(b,'recent',True)
        file=Path('private/renew/train')/str(s)/('2017' if j>=40 else '2018')/d/'last.pt'
        m.load_state_dict(torch.load(file,map_location='cpu',weights_only=True)['model'])
        w=json.loads((rl.select_seed(s)/f'{d}.json').read_text())['local']['params']
    else:
        m=rl.ev.read_net(b,s,'local')
        w=json.loads((rl.ev.home(t,d,s)/'params.json').read_text())['blend']['params']
    return m.eval(),np.array(w,'f')

@torch.no_grad()
def extract(b,m,u,columns,graphs):
    f=m.encode(b.graph)
    h=bm.last_states(m,b,f).cpu().numpy()
    reps={}
    for name,pair in zip(('real','swap'),zip(*graphs)):
        v,stats=memory(pair,u,h)
        reps[name]=v;reps[name+'_stats']=stats
    rows=gpu(u).long()
    seq=F.embedding(b.x[rows],F.pad(f[1],(0,0,0,1)))
    idx=torch.arange(len(rows),device='cuda');last=b.last[rows]
    hist=torch.cat([m.seq(chunk)[0] for chunk in seq.split(512)])
    prev=hist[idx,(last-1).clamp(min=0)]*(last>0)[:,None]
    prior=seq.cumsum(1)[idx,(last-1).clamp(min=0)]/last.clamp(min=1)[:,None]
    curr=seq[idx,last]
    c=F.cosine_similarity(curr,prior,dim=1)
    reads=[]
    for a in range(0,len(u),96):
        sl=slice(a,a+96)
        reads.append(rl.ev.votes(b,u[sl]).gather(1,gpu(columns[sl]).long()).cpu().numpy())
    reps.update(prev=prev.cpu().numpy(),item=curr.cpu().numpy(),hidden=h[u],agree=c.cpu().numpy(),
                graph=np.vstack(reads))
    return reps
def statrows(z,u):
    t=z['t'][u];valid=z['x'][u]<z['n'];age=int(z['cut'])-t
    last=np.where(valid,age,100000).min(1)
    prior=valid[:,1:]&(t[:,:-1]>0)
    gaps=np.log1p(np.maximum(np.diff(t),0))
    mean=(gaps*prior).sum(1)/prior.sum(1).clip(min=1)
    std=np.sqrt(((gaps-mean[:,None])**2*prior).sum(1)/prior.sum(1).clip(min=1))
    return np.column_stack([np.log1p(last),np.log1p(valid.sum(1)),mean,std,
        *[np.log1p((valid&(age<=k)).sum(1)) for k in (30,90,365)]]).astype('f')
def assemble(t,d,j):
    if not available(t,d,j):return
    if all(out(t,d,j,s).exists() for s in ed.seeds):return
    start=time.time()
    new=j in future[t]
    if new:rl.run(t,d,j,512,'wide')
    b=bm.bundle(t,d,j) if j==5 else rl.build(t,d,j)
    z=b.z
    ok=(z['y']>=0)&(z['target_day']<int(z['cut'])+90)
    u=z['row'][ok];uid=z['uid'][u]
    assert z['day'].max()<int(z['cut'])<=z['target_day'][ok].min()
    if new:bank=rd.rs.make(t,d,j,z,u)
    graphs=[graphpair(t,d,j,z,k,name) for k,name in enumerate(x for x in ed.domains[t] if x!=d)]
    stat=rl.st.make(z)
    columns={};info={}
    for s in ed.seeds:
        with np.load(root/'wide'/t/f'{d}_{s}_{j}.npz') as f:
            use=f['target_day']<int(z['cut'])+90
            assert np.array_equal(f['uid'][use],uid)
            columns[s]=f['col'][use];info[s]=dict(rank=f['base'][use],score=f['z'][use].astype('f'))
    rec={s:[] for s in ed.seeds}
    for sl,k,val in rl.st._blocks(stat,u):
        for s in ed.seeds:rec[s].append(np.take_along_axis(val,columns[s][sl],1))
    def hot(half):
        return np.log1p(np.bincount(z['item'],weights=np.exp2((z['day']-z['cut'])/half),minlength=b.n))
    pop=hot(365.);trend=hot(90.)-pop
    for s in ed.seeds:
        path=out(t,d,j,s)
        if path.exists():continue
        path.parent.mkdir(exist_ok=True,parents=True)
        m,w=weights(t,d,s,j,b)
        col=columns[s]
        rep=extract(b,m,u,col,graphs)
        if new:
            for condition,key in [(False,'peer'),(True,'wrong')]:
                rep[key]=bank.get(s,col,condition)[0].sum(2).astype('f')
        else:
            with np.load(pool.home/t/f'{d}_{s}_{j}.npz') as f:
                assert np.array_equal(f['uid'],uid)
                for key in ('peer','wrong'):rep[key]=f[key]
        recent=np.vstack(rec[s][::2])*w[4]+np.vstack(rec[s][1::2])*w[5]
        tmp=path.with_suffix('.part.npz')
        np.savez(tmp,**info[s],**rep,uid=uid,cut=int(z['cut']),day=z['target_day'][ok],cols=col,
                 ctx=statrows(z,u),pop=pop[col].astype('f'),trend=trend[col].astype('f'),recent=recent)
        tmp.replace(path)
        del m
    print(t,d,j,len(u),round(time.time()-start,1),flush=True)
if __name__=='__main__':
    settings=dev if 'dev' in sys.argv else future
    for t,js in settings.items():
        for j in js:
            for d in ed.domains[t]:
                round_cooling.cool()
                assemble(t,d,j);gc.collect();torch.cuda.empty_cache()
