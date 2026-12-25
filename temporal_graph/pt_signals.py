"""Fit transfer on two historical forecast dates. No user uses their own votes."""
from pt_pressure import *
from relation_edges import shuffled
from types import SimpleNamespace
import torch.nn as nn

def panel(b,j):
    d=b.domain
    if b.tag=='expanded':
        folder=Path('private/expanded-encoder')/(d+str(j))
        q=np.load(folder/'queries.npz')
    else:
        folder=old/'flow'/(d+str(j))
        q=np.load(folder/'panel.npz')
    x=q['x'];ix=q['ix'].astype('i');c=q['c']
    # Every prefix must coincide with the target-side incidence at its own date.
    h=b.h[j][ix];r,k=np.where(x<b.n)
    assert h.nnz==len(r) and np.all(h[r,x[r,k]].A1==1),(d,j)
    if j<3:
        if b.tag=='expanded':
            w=json.loads(Path('temporal_graph/flow/wide_init.json').read_text())[d]['time']
            prior=np.array(np.load(folder/'rank.npy',mmap_mode='r'),dtype='f')@np.array(w,'f')
        else:
            w=json.loads(Path('temporal_graph/flow/rhythm.json').read_text())[d]['forward']
            prior=sum(np.load(folder/(key+'.npy')).astype('f')@np.asarray(a,'f') for key,a in [('readout',w[:5]),('time',w[5:])])
    else:
        part='valid' if j==3 else 'test'
        assert np.array_equal(b.indices[part].cpu().numpy(),ix)
        assert np.array_equal(c,b.s[part][2].cpu().numpy())
        prior=None
    return ix,x,c,prior

def source(b,j,s,ix,x,c,wrong,alternative=None):
    folder=(store if j==5 else out)/b.tag/(b.domain+str(j))
    z=np.load(folder/(s+'ids.npz'))
    ids=z['a'];inv=np.full(len(b.gids),-1,'i');inv[ids]=np.arange(len(ids))
    u=inv[ix];ok=np.flatnonzero(u>=0)
    kernel=sp.load_npz(folder/(s+'.npz')).tocsr() if alternative is None else alternative
    if wrong:
        p=z['p'];kernel=kernel[p][:,p].tocsr()
    # row weights sum to at most one; weaker rows send less information
    S=sp.diags(1/(.12+kernel.sum(1).A1))@kernel
    h=b.h[j][ids].tocsr()
    T=sp.diags(1/np.maximum(1,np.diff(h.indptr)).astype('f'))@h
    # Remove the item distribution induced by the actual edge degree, not domain popularity alone.
    mass=S.sum(0).A1;pi=np.asarray(T.T@mass).ravel()/mass.sum().clip(min=1.e-8)
    A=sp.csr_matrix((np.ones(len(ok),'f'),(ok,u[ok])),shape=(len(u),len(ids)))@S
    conf=A.sum(1).A1
    eff=conf**2/(A.multiply(A).sum(1).A1+1e-8)
    pos=[];seq=[];flags=[];ptr=[]
    for start in range(0,len(u),1024):
        sl=slice(start,start+1024);W=A[sl]
        score=(W@T).tocsr()
        score.sum_duplicates()
        # Log support relative to the prevalence among source-retrieved neighbors.
        rows=np.repeat(np.arange(W.shape[0]),np.diff(score.indptr))
        score.data=np.log1p(score.data/(.001+conf[sl][rows]*pi[score.indices])).astype('f')
        q=x[sl];qok=q<b.n;idx=q.clip(max=b.n-1)
        prev=np.asarray(score[np.repeat(np.arange(len(q)),idx.shape[1]),idx.ravel()]).reshape(idx.shape)
        mean=np.log1p(conf[sl,None]*pi[idx]/(.001+conf[sl,None]*pi[idx]))
        hist=(prev-mean)*qok
        seq.append(hist)
        length=qok.sum(1)
        feat=np.stack([np.log1p(length)/2-1,conf[sl],np.log1p(eff[sl])/2-1,
                       hist.sum(1)/np.sqrt(length),hist[np.arange(len(q)),length-1],
                       np.max(hist,axis=1)],1)
        flags.append(feat.clip(-3,3))
        if j<3:
            items=c[sl]
            a=np.asarray(score[np.repeat(np.arange(len(q)),items.shape[1]),items.ravel()]).reshape(items.shape)
            prior=conf[sl,None]*pi[items]
            pos.append(a-np.log1p(prior/(.001+prior)))
        else:ptr.append(score)
    rec=dict(features=np.vstack(flags).astype('f'),seq=np.vstack(seq).astype('f'),confidence=conf.astype('f'),pi=pi.astype('f'))
    if j<3:rec['lift']=np.vstack(pos).astype('f')
    else:
        a=sp.vstack(ptr,format='csr')
        rec.update(values=a.data,index=a.indices,offset=a.indptr)
    return rec

def make_panels(tag):
    bs,_=ready(tag=='expanded')
    for b in bs:
        b.h.append(rolling_history(b.domain,b.gids.cpu().numpy(),tag=='expanded'))
        for j in [1,2,3,4]:
            folder=store/tag/(b.domain+str(j));folder.mkdir(exist_ok=True,parents=True)
            ix,x,c,t=panel(b,j)
            names=list(json.loads((out/b.tag/(b.domain+str(j))/'edges.json').read_text()))
            for k,s in enumerate(names):
                for wrong in [False,True]:
                    p=folder/(str(k)+('_swap' if wrong else '_real')+'.npz')
                    if p.exists():continue
                    a=source(b,j,s,ix,x,c,wrong)
                    np.savez(p,**a)
            np.savez(folder/'q.npz',ids=ix,x=x,c=c,t=t if t is not None else [],names=names)
            print(tag,b.domain,j,len(ix),names,flush=True)
if __name__=='__main__':
    for ds in sys.argv[1:]:make_panels(ds)
