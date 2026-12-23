"""Source-only 64D sketch. A local client builds candidate prototypes in each source space."""
from readout import *
def sketch(h,seed):
    rng=np.random.default_rng(seed)
    n,m=h.shape
    q=(sp.diags(h.sum(1).A1.clip(min=1)**(-.5))@h@sp.diags(h.sum(0).A1.clip(min=1)**(-.25))).tocsr()
    z=q@rng.standard_normal((m,80),dtype='f')
    for _ in range(3):
        z=np.linalg.qr(z,mode='reduced')[0]
        z=q@(q.T@z)
    z=np.linalg.qr(z,mode='reduced')[0]
    a=q.T@z
    _,vec=np.linalg.eigh(a.T@a)
    # Remove the leading global activity direction, keep 64 user factors.
    u=z@vec[:,-65:-1]
    u[h.getnnz(axis=1)==0]=0
    return u/np.maximum(np.linalg.norm(u,axis=1,keepdims=True),1e-6)
def build_panel():
    H={d:matrix(d,end)[0] for d in dom}
    X={s:sketch(h,700+i) for i,(s,h) in enumerate(H.items())}
    for di,d in enumerate(dom):
        h=H[d]
        for part in ['valid','test']:
            u,_,c=queries(d,h,part)
            scores=np.zeros(c.shape,'f')
            wrong=np.zeros_like(scores)
            count=np.zeros(len(u),'f')
            for j,s in enumerate(dom):
                if s==d:continue
                degree=H[s].getnnz(axis=1)
                shared=(degree>0)&(h.getnnz(axis=1)>0)
                src=X[s].copy()
                src[~shared]=0
                src[shared]-=src[shared].mean(0)
                # For each target item, sum other consumers' external vectors.
                # Query users cannot contribute to any candidate in the fixed panels.
                norm=(h.T@shared.astype('f')+4)**.5
                proto=(h.T@src)/norm[:,None]
                count+=shared[u]
                rng=np.random.default_rng(430+di*10+j)
                perm=np.arange(len(shared))
                for k in np.unique(degree[shared]):
                    a=rng.permutation(np.where(shared&(degree==k))[0])
                    if len(a)>1:perm[a]=np.roll(a,1)
                for l in range(0,len(u),128):
                    ix=slice(l,l+128)
                    scores[ix]+=8*gather_dense(src[u[ix]]@proto.T,c[ix])
                    wrong[ix]+=8*gather_dense(src[perm[u[ix]]]@proto.T,c[ix])
            norm=np.sqrt(count[:,None].clip(min=1))
            np.savez(out/(d+part+'_sketch.npz'),aligned=scores/norm,shuffled=wrong/norm)
            print(d,part,int((count>0).sum()),flush=True)
def gather_dense(a,c):return np.take_along_axis(a,c,1)
def score(tags):
    cfg=json.loads((out/'readout.json').read_text())
    summary={}
    for tag in tags:
        p=base/tag
        summary[tag]={}
        for k in ['native','direction','clock']:
            log={}
            for part in ['valid','test']:
                alpha=cfg[tag][k]['alpha'] if k!='native' else 0
                with np.load(p/(part+'.npz')) as z:
                    base_z={d:z[d]+(alpha*np.load(out/(d+'_'+part+'_'+k+'.npy')) if alpha else 0) for d in dom}
                def load_msg(d,part):
                    with np.load(out/(d+part+'_sketch.npz')) as f:return {q:f[q] for q in f.files}
                msg={d:load_msg(d,part) for d in dom}
                def get(a,y):return {d:rank(base_z[d]+a*msg[d][y]) for d in dom}
                if part=='valid':
                    grid=[0,.125,.25,.5,1.]
                    curve=[np.mean([metrics(r)[0] for r in get(a,'aligned').values()]) for a in grid]
                    beta=grid[np.argmax(curve)]
                    log.update(curve=curve,beta=beta)
                else:
                    # Also retain a pre-specified constant-strength diagnostic, even if beta is zero.
                    for name,a,y in [('base',0,'aligned'),('real',beta,'aligned'),('wrong',beta,'shuffled'),('fixed',.25,'aligned'),('fixedWrong',.25,'shuffled')]:
                        r=get(a,y);log[name]=[metrics(v).tolist() for v in r.values()]
                        np.savez(out/(tag+'_'+k+'_'+name+'.npz'),**r)
            summary[tag][k]=log
            print(tag,k,beta,*(round(np.mean(log[r],0)[0],4) for r in ['base','real','wrong','fixed','fixedWrong']),flush=True)
    (out/'sketch.json').write_text(json.dumps(summary))
if __name__=='__main__':
    if 'prepare' in sys.argv:build_panel()
    score([k for k in sys.argv[1:] if k!='prepare'])
