"""Train-only, disjoint-cutoff panels for end-to-end temporal encoders."""
from refresh_equal import *
from pathlib import Path
flow=base/'flow';flow.mkdir(exist_ok=True)
export=Path('temporal_graph/flow');export.mkdir(exist_ok=True)
times=[0,14975,15706,16071,16436] if corp=='douban' else [0,14610,16071,16801,16801]
def shrink(x,k):
    # Keep the k largest neighbors, preserving their total row mass.
    x=x.tocsr();x.eliminate_zeros()
    if k is None:return x
    arr=[];ptr=[0];values=[]
    for l,r in zip(x.indptr,x.indptr[1:]):
        v=x.data[l:r]
        ix=np.argpartition(v,-k)[-k:] if len(v)>k else np.arange(len(v))
        arr.append(x.indices[l:r][ix])
        total=v.sum()
        values.append(v[ix]*(total/v[ix].sum() if len(ix) else 1))
        ptr.append(ptr[-1]+len(ix))
    b=sp.csr_matrix((np.concatenate(values),np.concatenate(arr),np.asarray(ptr)),shape=x.shape)
    b.sort_indices()
    return b
def prepare(d,j):
    p=flow/f'{d}{j}'
    if (p/'info.json').exists():return
    p.mkdir(exist_ok=True)
    t=times[j]
    hist=rolling(d) if j==4 and corp=='douban' else {u:[r for r in h if r[1]<t] for u,h in train[d].items()}
    index={u:i for i,u in enumerate(hist)}
    H=incidence(d,{k:v for k,v in hist.items() if v})
    h,g,f=H
    degree=h.sum(0).A1
    ng=shrink(f,96);ng=sp.diags(1/ng.sum(1).A1.clip(min=1e-6))@ng
    back=shrink(f.T.copy(),96);back=sp.diags(1/back.sum(1).A1.clip(min=1e-6))@back
    for k,v in [('f',ng),('b',back)]:sp.save_npz(p/(k+'.npz'),v)
    n=len(degree)
    if j<3:
        rng=np.random.default_rng(421+j)
        items=[];u=[];seq=[]
        support=np.flatnonzero(degree>0)
        for uid,a in hist.items():
            if not a:continue
            y=next((i for i,r in train[d][uid] if t<=r<times[j+1]),None)
            if y is None or degree[y]==0:continue
            prefix=[i for i,r in a]
            block=set(prefix+[y])
            ix=[i for i in rng.choice(support,min(300,len(support)),replace=False) if i not in block][:255]
            items.append([y]+ix);u.append(uid);seq.append(prefix)
        c=np.array(items)
    else:
        u,seq,c=queries(d,None,'valid' if j==3 else 'test')
    q=sp.csr_matrix((np.ones(sum(map(len,seq)),'f'),np.concatenate(seq),np.cumsum([0]+list(map(len,seq)))),shape=(len(seq),n))
    last=np.array([a[-1] for a in seq])
    fn=p/'readout.npy'
    graph=np.lib.format.open_memmap(fn,'w+',dtype='f2',shape=(len(seq),c.shape[1] if j<3 else n,5))
    for i in range(0,len(seq),96):
        sl=slice(i,i+96)
        graph[sl,:,0]=np.log1p(degree[c[sl]] if j<3 else degree)
        for k,a in enumerate((q[sl]@g,q[sl]@f,g[last[sl]],f[last[sl]]),1):
            y=a.toarray()
            if j<3:y=np.take_along_axis(y,c[sl],axis=1)
            graph[sl,:,k]=np.log1p(100*y)
    del graph
    lens=np.array(list(map(len,seq)))
    s=np.full((len(seq),max(lens)),n,dtype='i')
    for i,a in enumerate(seq):s[i,:len(a)]=a
    np.savez(p/'panel.npz',uid=u,ix=[index[k] for k in u],x=s,pos=lens-1,c=c)
    # Source-to-target message with one coordinate frame per source. No target labels.
    messages=[]
    umap=np.array([k for k,v in hist.items() if v])
    for src in dom:
        if src==d:continue
        a=rolling(src) if j==4 and corp=='douban' else train[src]
        length=np.zeros(len(idmap),'i')
        for uid,e in a.items():length[uid]=sum(r<t for _,r in e)
        key=base/'route'/f'{src}_{t}_factor.npy'
        if key.exists():z=np.load(key)
        else:
            # Independent source-only factorization at the first cutoff.
            hs=matrix(src,t)[0]
            m=sp.diags(hs.sum(1).A1.clip(min=1)**-.5)@hs@sp.diags(hs.sum(0).A1.clip(min=1)**-.25)
            v=np.random.default_rng(42).normal(size=(m.shape[1],80)).astype('f')
            for _ in range(4):
                q=np.linalg.qr(m@v)[0]
                v=np.linalg.qr(m.T@q)[0]
            U,S,_=np.linalg.svd(m@v,full_matrices=False)
            z=U[:,1:65]*S[1:65];z-=z[length>0].mean(0)
            z=z/np.linalg.norm(z,axis=1,keepdims=True).clip(min=1e-8)*(length>0)[:,None]
        proto=(h.T@z[umap])/np.sqrt(degree[:,None]+4)
        messages.append((z[u],proto,length[u]))
    np.savez(p/'message.npz',v=np.stack([e[0] for e in messages],1),proto=np.stack([e[1] for e in messages],1),length=np.stack([e[2] for e in messages],1))
    info=dict(domain=d,cut=t,users=len(hist),n=n,queries=len(seq),groups=int((lens>0).sum()))
    (p/'info.json').write_text(json.dumps(info))
    print(d,j,n,len(seq),flush=True)
if __name__=='__main__':
    for d in sys.argv[1:]:
        for j in range(1,5):prepare(d,j);gc.collect()
