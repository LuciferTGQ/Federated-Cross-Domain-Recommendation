"""Rebuild the target from retained training events only. Source training never sees the target."""
from joint import *
import prefix_panel as pp
from snapshots import tensor,LocalGraph,operator
from pathlib import Path
from types import SimpleNamespace
import hashlib
store=out/'sparse'
assert pp.idmap=={k:i for i,k in enumerate(sorted(pp.idmap))}
def retained(d,config):
    k=int(config[1:])
    def pick(u,records):
        if config[0]=='k':return records[-k:]
        if config[0]=='r':
            order=sorted(range(len(records)),key=lambda i:hashlib.sha256(f'42-{u}-{i}'.encode()).digest())
            return [records[i] for i in sorted(order[:k])]
        raise ValueError(config)
    return {u:pick(u,s) for u,s in pp.ev[d].items()}

def prepare(d,config):
    path=store/d/config
    if (path/'counts.json').exists():return
    path.mkdir(exist_ok=True,parents=True)
    orig=pp.ev[d];hist=retained(d,config);pp.ev[d]=hist
    users=np.array(list(hist))
    train=[hist[u] for u in users]
    n=int((root/d/'num_items.txt').read_text())
    x=np.full((len(train),16),n,np.int32)
    t=np.full_like(x,-1)
    for i,r in enumerate(train):x[i,:len(r)],t[i,:len(r)]=zip(*r)
    assert np.all(np.diff(t,axis=1)[t[:,1:]>=0]>0)
    np.savez(path/'history.npz',items=x,times=t,gids=users)
    src=[s for s in dom if s!=d]
    multi=np.array([sum(u in pp.ev[s] for s in src) for u in users])
    sizes=(x<n).sum(1)
    meta=dict(target=d,config=config,users=len(users),interactions=int(sizes.sum()),transitions=int((sizes-1).sum()),sources=src)
    dummy=SimpleNamespace(args=SimpleNamespace(gpu='0',cuda=True),domain='sparse')
    for j,end in enumerate(cuts[1:],1):
        h,r=pp.matrix(d,end)
        g,f=pp.operators(d,h,end)
        h=h[users].tocsr()
        with np.errstate(divide='ignore',invalid='ignore'):
            a,rw=LocalGraph.fedhcdr_construct_hyper_A_from_H(dummy,h,n_rw=steps)
        v=operator(h.T.tocsr())
        assert torch.isfinite(rw).all()
        f=f.tocoo()
        torch.save((tensor(a),tensor(v),rw,torch.from_numpy(np.diff(h.indptr)>0)),path/f'frame{j}.pt')
        deg=h.sum(0).A1
        known=(t>=0)&(t<end)
        assert int(h.nnz)==int(known.sum())
        np.savez(path/f'table{j}.npz',src=f.row,dst=f.col,v=f.data,x=np.where(known,x,n),
                 degree=deg,age=np.log((r.sum(0).A1+1)/(deg+2)))
        print(config,j,h.nnz,int((deg>0).sum()),flush=True)
        del a,g,rw,v,f
    meta.update(items=n,observed=int((deg>0).sum()))
    lookup={u:i for i,u in enumerate(users)}
    for part in ['valid','test']:
        rows=records(d,part)
        idx=np.array([lookup[pp.idmap[r[0]]] for r in rows])
        target=np.array([r[-1] for r in rows])
        assert not (x[idx]==target[:,None]).any()
        mask=multi[idx]>0
        meta[part]=dict(total=len(rows),overlap=int(mask.sum()),cold=int((deg[target]==0).sum()),
                        cold_overlap=int((deg[target[mask]]==0).sum()))
        np.savez(path/(part+'.npz'),idx=idx,overlap=mask,count=multi[idx],warm=deg[target]>0)
    (path/'counts.json').write_text(json.dumps(meta))
    pp.ev[d]=orig

def source(d,seed):
    path=store/'source';path.mkdir(exist_ok=True,parents=True)
    name=path/f'{d}{seed}.pt'
    if name.exists():return
    torch.manual_seed(seed)
    b=dataset(pp.idmap,d)
    m=SeqHCDR(b,'seqMix').cuda()
    opt=torch.optim.Adam(m.parameters(),lr=.003)
    x=b.s['train'][0]
    for rnd in range(6):
        cooling.cool()
        m.train();batches=[]
        for j,(ix,targets) in enumerate(b.groups):
            for u in ix[torch.randperm(len(ix),device='cuda')].split(896):batches.append((j,u))
        for idx in torch.randperm(len(batches)).tolist():
            j,u=batches[idx];y=b.groups[j][1][u]
            opt.zero_grad(set_to_none=True)
            f=m.encode(b.frames[j])
            z=m.predict(x[u],u,f)
            loss=F.cross_entropy(m.out(z[y>=0]),y[y>=0])
            if j:loss=loss+m.aux(u,None,b.frames[j],f)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
        print('source',d,seed,rnd+1,flush=True)
    m.eval()
    pack=[]
    with torch.no_grad():
        for j in (1,2,3):
            tab=b.tables[j];ix=torch.where(tab.lens>0)[0]
            z=m.predict(tab.x[ix],ix,m.encode(b.frames[j]))[torch.arange(len(ix)),tab.lens[ix]-1]
            vec=F.normalize(z-z.mean(0),dim=1)*8
            pack.append((b.gids[ix].cpu(),tab.lens[ix].cpu(),vec.cpu()))
    torch.save(m.state_dict(),path/f'{d}{seed}_weights.pt')
    torch.save(pack,name)
if __name__=='__main__':
    target=sys.argv[1]
    for token in sys.argv[2:]:
        if token.isdigit():
            for d in dom:
                if d!=target:source(d,int(token))
        else:prepare(target,token)
