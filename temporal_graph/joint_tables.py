"""Snapshot inputs for joint training, CPU and compact disk storage."""
from prefix_panel import *
folder=base/'joint'
folder.mkdir(exist_ok=True)
starts={'douban':14975,'amazon3':14610,'shop':7*86400}
if __name__=='__main__':
    for d in dom:
        for j,t in enumerate((starts[corp],cut,end),1):
            path=folder/f'{d}_{j}.npz'
            if path.exists():continue
            h,r=matrix(d,t)
            g,f=operators(d,h,t)
            n=h.shape[1]
            ids=np.array([idmap[a[0]] for a in rows[d]])
            x=np.full((len(ids),16),n,np.int32)
            for i,u in enumerate(ids):
                seq=[v for v,a in ev[d][u] if a<t]
                x[i,:len(seq)]=seq
            assert np.array_equal(h[ids].getnnz(axis=1),(x<n).sum(1))
            f=f.tocoo()
            deg=h.sum(0).A1
            age=np.log((r.sum(0).A1+1)/(deg+2))
            np.savez(path,src=f.row,dst=f.col,v=f.data,x=x,degree=deg,age=age,global_id=ids,cut=t)
            print(d,t,h.nnz,f.nnz,flush=True)
            del g,f
