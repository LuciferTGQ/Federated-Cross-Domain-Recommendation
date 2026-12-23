"""Order-specific hyperedges from pre-cutoff histories. Direction against matched reversals."""
from graph import *
from combine import norm,add,valid,rank
def feature(d):
    rows=records(d,'train')
    n=int((root/d/'num_items.txt').read_text())
    ii=[];jj=[];vv=[]
    total=sum(len(r)-1 for r in rows)
    deg=np.bincount([i for r in rows for i in r[1:]],minlength=n).clip(min=1)
    for r in rows:
        k=len(r)-1
        for l,i in enumerate(r[1:],1):
            ii.extend([i]*(k-l));jj.extend(r[l+1:])
            vv.extend([(1-k/total)/k]*(k-l))
    m=sp.csr_matrix((np.array(vv,'f')/np.sqrt(deg[ii]*deg[jj]),(ii,jj)),shape=(n,n))
    uid={r[0]:j for j,r in enumerate(rows)}
    for s in ('valid','test'):
        _,x,c=evaluation(uid,d,s,n)
        ahead=take(x@m,c).astype('f')
        behind=take(x@m.T,c).astype('f')
        g=np.load(out/(d+s+'.npz'))['graph']
        # Positive and sampled negatives are disjoint from the current history.
        np.testing.assert_allclose(np.log1p(100*(ahead+behind)),g,atol=1e-5)
        np.savez(out/(d+s+'order.npz'),ahead=ahead,behind=behind)
def apply(tag,panel):
    p=out/tag
    cfg=json.loads((p/'combo.json').read_text())
    a,b=cfg['local_coeff'],cfg['cross_coeff']
    def scores(part):
        with np.load(p/(part+'.npz')) as f:return [norm(f[d]) for d in dom]
    def blend(part,w,flip=False):
        z=scores('reverse' if flip else part)
        result=[]
        for i,d in enumerate(dom):
            f,r,ext=panel[part][d]
            h=norm(np.log1p(100*((1+w)*f+(1-w)*r)))
            result.append(z[i]+a*h+b*ext)
        return result
    curve=[valid(blend('valid',w)) for w in [0,.5,1]]
    w=[0,.5,1][np.argmax(curve)]
    res=dict(weight=w,curve=curve)
    save={}
    for name,coef in [('symmetric',0),('forward',w),('backward',-w),('reverse',w)]:
        z=blend('test',coef,name=='reverse')
        res[name]=[stats(x).tolist() for x in z]
        for d,r in zip(dom,rank(z)):save[name+d]=r
    np.savez(p/'ordered.npz',**save)
    (p/'ordered.json').write_text(json.dumps(res,indent=2))
    print(tag,w, 'symmetric forward backward reverse',*[round(np.mean(res[k],0)[0],3) for k in ('symmetric','forward','backward','reverse')],flush=True)
if __name__=='__main__':
    import sys
    for d in dom:
        if not (out/(d+'testorder.npz')).exists():feature(d)
    panel={}
    for s in ('valid','test'):
        panel[s]={}
        for d in dom:
            z=np.load(out/(d+s+'order.npz'))
            panel[s][d]=(z['ahead'],z['behind'],norm(np.load(out/(d+s+'.npz'))['cross']))
    for tag in sys.argv[1:]:apply(tag,panel)
