"""Use the peers' *later* target interactions as labels for their earlier source histories."""
import numpy as np
import scipy.sparse as sp
import time
from relation_edges import root,shuffled,top_k,data,rolling_history,json,Path,sys

def profiles(tag,ds):
    big=tag=='expanded'
    cut=2016 if big else 2014
    years=[int(np.datetime64(str(t)+'-01-01').astype(int)) for t in range(cut-3,cut+1)]
    for d,(ids,hs) in ds.items():
        folder=Path('private/amazon-expanded' if big else 'private/douban-seq')/d
        seq=[list(map(int,s.split()))[1:] for s in (folder/'train_data.txt').read_text().splitlines()]
        days=json.loads((folder/'train_days.json').read_text())
        h=hs[3];before=[]
        time_axis=np.array([t for ts in days for t in ts if t<years[-1]])
        item=np.concatenate(seq)
        row=np.repeat(np.arange(len(ids)),list(map(len,seq)))
        assert len(row)==len(time_axis)
        for boundary in years:
            mask=time_axis<boundary
            b=sp.csr_matrix((np.ones(mask.sum(),'f'),(row[mask],item[mask])),shape=h.shape)
            before.append(b)
        assert (h!=before[-1]).nnz==0
        recent=rolling_history(d,ids,big)
        annual=[(b-a).maximum(0).tocsr() for a,b in zip(before,before[1:]+[recent])]
        for a in annual:a.eliminate_zeros()
        yield d,(ids,before,annual,[h,recent])

def relation(x,w):
    x=x.multiply(w).tocsr()
    return sp.diags(1/np.sqrt(x.multiply(x).sum(1).A1+.1))@x
def broadcast(h,peer,origin,ranking):
    w=(h.sum(0).A1+4)**(-.25)
    q=relation(h,w);p=relation(peer,w).T.tocsr()
    parts=[]
    for start in range(0,h.shape[0],256):
        pos=np.arange(start,min(start+256,h.shape[0]))
        sim=(q[ranking[pos]]@p).tocsr()
        # Never link to one's own outcomes, including when a peer appears in multiple years.
        r=np.repeat(pos,np.diff(sim.indptr));v=origin[sim.indices]
        sim.data[(r==v)|(ranking[r]==v)]=0
        sim.eliminate_zeros()
        k=top_k(sim,96)
        k.data**=2
        parts.append(k)
    k=sp.vstack(parts,format='csr')
    return sp.diags(1/(.12+k.sum(1).A1))@k

def make(tag):
    start=time.time()
    allh=dict(profiles(tag,data(tag=='expanded')))
    for d,(ids,_,target,_) in allh.items():
        for phase in (0,1):
            path=root/tag/(d+str(3+phase))
            for s,(uid,before,_,current) in allh.items():
                if d==s:continue
                f=path/(s+'_future.npz')
                if f.exists():continue
                ab=np.load(path/(s+'ids.npz'));a,b,p=ab['a'],ab['b'],ab['p']
                assert np.array_equal(ids[a],uid[b])
                x=current[phase][b]
                sources=[];ys=[];who=[]
                for t in range(phase,phase+3):
                    z=before[t][b];y=target[t][a]
                    ok=np.flatnonzero((np.diff(z.indptr)>0)&(np.diff(y.indptr)>0))
                    sources.append(z[ok]);ys.append(y[ok]);who.append(ok)
                peer=sp.vstack(sources);origin=np.concatenate(who)
                label=sp.vstack(ys)
                # Only a matrix of (destination account, peer-year, weight) is required.
                # Recompute the votes locally, with no transmission of item IDs.
                sp.save_npz(path/(s+'_outcome.npz'),label,compressed=False)
                for name,rank in [('wrongfuture',p),('future',np.arange(len(a)))]:
                    k=broadcast(x,peer,origin,rank)
                    sp.save_npz(path/(s+'_'+name+'.npz'),k,compressed=False)
                print(tag,phase,s,d,x.shape[0],len(origin),k.nnz,round(time.time()-start,1),flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:make(tag)
