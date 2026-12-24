"""Cross-client preference evidence. Inputs stop at each panel's calendar cutoff."""
from flow_data import *
from wide_panels import cache,names
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
bank=Path('private/sequence-neighbors')
bank.mkdir(exist_ok=True)
def folder(d,j):return (cache if d in names else flow)/f'{d}{j}'
def panel_q(d,j):
    p=folder(d,j)
    return np.load(p/('queries.npz' if d in names else 'panel.npz'))
def metadata(d,j):
    p=folder(d,j)
    if d in names:
        q=panel_q(d,j)
        return q['uid'],sp.load_npz(p/'h.npz')
    h=rolling(d) if j==4 else train[d]
    n=int((root/d/'num_items.txt').read_text())
    seq=[[i for i,r in a if r<times[j]] for a in h.values()]
    k=list(map(len,seq))
    x=sp.csr_matrix((np.ones(sum(k),'f'),np.concatenate(seq).astype('i'),np.cumsum([0]+k)),shape=(len(seq),n))
    return np.array(list(h)),x
def source_weights(h,qs,swapped):
    # Target participants and source histories use the same row order locally in this simulation.
    # Item columns do not leave the source. Discount common items and normalize for history length.
    z=h.multiply((h.sum(0).A1+4)**(-.25)).tocsr()
    z=(sp.diags(1/np.sqrt(z.multiply(z).sum(1).A1+.1))@z).tocsr()
    zt=z.T.tocsr();parts=[]
    for st in range(0,len(qs),256):
        ids=qs[st:st+256]
        x=(z[ids]@zt).tocsr()
        x.data[np.repeat(ids,np.diff(x.indptr))==x.indices]=0
        x.eliminate_zeros()
        ptr=[0];cols=[];vals=[]
        for a,b in zip(x.indptr[:-1],x.indptr[1:]):
            v=x.data[a:b]
            y=np.argpartition(v,-96)[-96:] if len(v)>96 else np.arange(len(v))
            u=v[y]**2
            cols.append(x.indices[a:b][y]);vals.append(u/(.12+u.sum()))
            ptr.append(ptr[-1]+len(y))
        parts.append(sp.csr_matrix((np.concatenate(vals),np.concatenate(cols),np.asarray(ptr)),shape=x.shape))
    out=sp.vstack(parts,format='csr')
    # Placebo swaps within equal-length source prefixes; never use the query's own target history.
    wrong=out[swapped]
    wrong.data[np.repeat(qs,np.diff(wrong.indptr))==wrong.indices]=0
    wrong.eliminate_zeros()
    return out,wrong
def make(d,j,states):
    p=bank/f'{d}{j}';p.mkdir(exist_ok=True)
    if (p/'done.json').exists():return
    ids,h=states[d];q=panel_q(d,j);qs=q['ix']
    assert np.array_equal(ids[qs],q['uid'][qs] if d in names else q['uid'])
    total=0;other=0;cnt=0
    for s,(src,hm) in states.items():
        if s==d:continue
        a,b=np.intersect1d(ids,src,return_indices=True)[1:]
        m=sp.csr_matrix((np.ones(len(a),'f'),(a,b)),shape=(len(ids),len(src)))@hm
        m=sp.diags((np.diff(h.indptr)>0).astype('f'))@m
        length=np.diff(m.indptr)[qs]
        sh=np.arange(len(qs))
        for r in np.unique(length):
            i=np.flatnonzero(length==r)
            sh[i]=np.roll(i,1)
        z,w=source_weights(m,qs,sh)
        total+=z;other+=w;cnt+=1
    c=q['c'];x=q['x'];r,t=np.where(x<h.shape[1])
    for k,z in [('real',total),('wrong',other)]:
        z=z*(1/cnt)
        sp.save_npz(p/(k+'.npz'),z,compressed=False)
        val=np.zeros(c.shape,'f');past=np.zeros(x.shape,'f')
        for i in range(0,len(c),512):
            sl=slice(i,i+512)
            mat=z[sl]@h
            val[sl]=np.asarray(mat[np.arange(mat.shape[0])[:,None],c[sl]].toarray())
            row,pos=np.where(x[sl]<h.shape[1])
            past[sl][row,pos]=np.asarray(mat[row,x[sl][row,pos]]).ravel()
        np.savez(p/(k+'.signals.npz'),val=np.log1p(100*val),past=np.log1p(100*past))
    qinfo=dict(d=d,j=j,rows=len(qs),pairs=total.nnz,active=int(np.count_nonzero(np.diff(total.indptr))))
    (p/'done.json').write_text(json.dumps(qinfo))
    print(qinfo,flush=True)
def basis(d):
    if d in names:return np.array(json.loads((export/'wide_init.json').read_text())[d]['time'],'f')
    return np.array(json.loads((export/'rhythm.json').read_text())[d]['forward'],'f')
def graph_scores(d,j):
    p=folder(d,j);w=basis(d)
    if d in names:g=np.load(p/'rank.npy',mmap_mode='r')
    else:
        a=np.load(p/'readout.npy',mmap_mode='r');b=np.load(p/'time.npy',mmap_mode='r')
        return np.einsum('ijk,k->ij',a,w[:5])+np.einsum('ijk,k->ij',b,w[5:])
    return np.einsum('ijk,k->ij',g,w)
def choose(d):
    # Conditional likelihood for one bounded non-negative extra coefficient on the training panel only.
    g=graph_scores(d,2);s=np.load(bank/f'{d}2'/'real.signals.npz')['val']
    def loss(a):
        y=g+a*s
        return float((logsumexp(y,1)-y[:,0]).mean(dtype='d'))+.001*a*a
    opt=minimize_scalar(loss,bounds=(0.,2.),method='bounded',options={'xatol':1e-4})
    alpha=float(opt.x) if opt.fun<loss(0) else 0.
    rec=dict(alpha=alpha,loss=loss(0),fitted=loss(alpha))
    g=graph_scores(d,3);q=panel_q(d,3)
    c=q['c']
    if d not in names:g=np.take_along_axis(g,c,axis=1)
    for key in ['base','real','wrong']:
        v=g if key=='base' else g+alpha*np.load(bank/f'{d}3'/(key+'.signals.npz'))['val']
        r=1+((v>v[:,:1])|((v==v[:,:1])&(c<c[:,:1]))).sum(1)
        rec[key]=metrics(r).mean(0).tolist()
    print(d,round(alpha,4),[round(rec[k][0],4) for k in ['base','real','wrong']],flush=True)
    return rec
if __name__=='__main__':
    for tag,domains in [('douban',dom),('expanded',names)]:
        if tag not in sys.argv:continue
        for j in range(1,5):
            states={d:metadata(d,j) for d in domains}
            for d in domains:make(d,j,states)
            del states
        rec={d:choose(d) for d in domains}
        (export/(tag+'_neighbor_fit.json')).write_text(json.dumps(rec,indent=1))
