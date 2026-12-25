"""Train-only features for a matched local control. Explicitly separate a repeat from a new item."""
from cover_mbg_data import *
from scipy.special import logsumexp
from scipy.optimize import minimize
from sparse_summary import metrics
def scores(d):
    u,X,ll,n=read(d,'train')
    H=chart(X,n)
    pop=np.log1p(H.sum(0).A1)
    norm=1/H.sum(0).A1.clip(min=1)**.5
    g=H.multiply(norm).tocsr()
    C=(g.T@sp.diags(1/ll.astype('f'))@g).tocsr()
    C.setdiag(0);C.eliminate_zeros()
    a,k=np.where(X[:,1:]<n)
    T=sp.csr_matrix((np.ones(len(a),'f'),(X[a,k],X[a,k+1])),shape=(n,n))
    P=sp.diags(1/T.sum(1).A1.clip(min=1))@T
    P=P.tocsr()
    for t in ['valid','test']:
        f=home/d/(t+'_feat.npy')
        if f.exists():continue
        z=np.load(home/d/(t+'.npz'));x=z['x'];c=z['c']
        dest=np.lib.format.open_memmap(f.with_suffix('.tmp'),mode='w+',dtype='f',shape=(*c.shape,6))
        for i in range(0,len(x),384):
            sl=slice(i,i+384);a=x[sl];col=c[sl]
            r,k=np.where(a<n);l=(a<n).sum(1);last=a[np.arange(len(a)),l-1]
            h=sp.csr_matrix((np.exp2((k+1-l[r])/3).astype('f'),(r,a[r,k])),shape=(len(a),n))
            def get(mat):return np.asarray(mat[np.repeat(np.arange(len(col)),col.shape[1]),col.ravel()]).reshape(col.shape)
            dest[sl]=np.stack([pop[col],np.log1p(100*get(h@C)),np.log1p(100*get(C[last])),
                       np.log1p(100*get(P[last])),get(h),(last[:,None]==col).astype('f')],2)
        del dest
        f.with_suffix('.tmp').replace(f)
def read_np(path):return np.load(path,mmap_mode='r')
def calc(v):return 1+(v[:,1:]>v[:,:1]).sum(1)
def rankinfo(v):
    # FedDCSR uses a strict > count. Also compute the expected metric of an
    # exactly uniform tie shuffle (not the metric at the expected rank).
    if not np.isfinite(v).all():raise ValueError('Nonfinite logit')
    first=calc(v)
    count=1+(v[:,1:]==v[:,:1]).sum(1)
    scale=np.vstack([np.zeros((1,3)),metrics(np.arange(1,v.shape[1]+1)).cumsum(0)])
    value=(scale[first+count-1]-scale[first-1])/count[:,None]
    return first,count,value
def compose(d,method):
    p=home/d
    def feat(t):
        F=read_np(p/f'{t}_feat.npy')
        a=None if method=='stat' else read_np(home/method/f'{d}_{t}.npy')
        return F,a
    va,za=feat('valid')
    def objective(w):
        w=w.astype('f')
        loss=2.*(w@w);grad=4.*w.astype('d')
        for i in range(0,len(va),768):
            sl=slice(i,i+768);X=va[sl]
            z=X@w[:6]
            if za is not None:z+=w[6]*za[sl]
            den=logsumexp(z,1)
            loss+=(den-z[:,0]).sum(dtype='d')
            prob=np.exp(z-den[:,None]);prob[:,0]-=1
            grad[:6]+=np.einsum('ab,abc->c',prob,X,dtype='d')
            if za is not None:grad[6]+=np.sum(prob*za[sl],dtype='d')
        return float(loss),grad
    n=6+int(za is not None)
    opt=minimize(objective,np.zeros(n),bounds=[(0.,5.)]*n,jac=True,method='L-BFGS-B',options={'maxiter':45,'ftol':1e-7})
    del va,za
    X,z=feat('test');v=X@opt.x[:6].astype('f')
    if z is not None:v+=z*opt.x[6].astype('f')
    return rankinfo(v),dict(weights=opt.x.tolist(),loss=float(opt.fun),iterations=opt.nit,status=opt.message)
def audit(d,ref):
    for t in ['valid','test']:
        q=np.load(home/d/(t+'.npz'))
        old_u,old_x,ll,n=read(d,t)
        assert np.array_equal(q['ids'],old_u)
        assert np.array_equal(q['c'][:,0],old_x[np.arange(len(ll)),ll-1])
        old_x[np.arange(len(ll)),ll-1]=n
        assert np.array_equal(q['x'],old_x[:,:15])
        digest=hashlib.sha256(q['c'][:,1:].astype('i').tobytes()).hexdigest()
        assert f'Panel {d} {t} {digest}' in ref,(d,t,digest)
def summary(v,repeat):
    return dict(all=v.mean(0).tolist(),novel=v[~repeat].mean(0).tolist(),
                repeat=v[repeat].mean(0).tolist() if repeat.any() else None)
def clustered(values,pairs):
    # Resample accounts within each domain (identical domain-external codes
    # have no known link). A resampled account retains all of its queries.
    rng=np.random.default_rng(3238)
    result={}
    for subset in ['all','novel']:
        samples=0;mean=0
        for u,rep,views in values:
            take=~rep if subset=='novel' else np.ones_like(rep)
            ix=np.unique(u[take],return_inverse=True)[1]
            x=np.column_stack([np.ones(len(ix))]+[(views[a]-views[b])[take] for a,b in pairs])
            mean+=x[:,1:].mean(0)/len(values)
            t=np.zeros((1+ix.max(),x.shape[1]));np.add.at(t,ix,x)
            n=len(t);s=[]
            for _ in range(20):
                y=rng.integers(n,size=(100,n))+np.arange(100)[:,None]*n
                freq=np.bincount(y.ravel(),minlength=100*n).reshape(100,n)
                z=freq@t
                s.append(z[:,1:]/z[:,:1])
            samples+=np.concatenate(s,0)/len(values)
        a=np.column_stack([mean,*np.quantile(samples,[.025,.975],axis=0)]).reshape(len(pairs),3,3)
        result[subset]={k+' minus '+l:r.tolist() for (k,l),r in zip(pairs,a)}
    return result
def report(methods):
    ref=Path('private/mbg-paper/FedDCSR/console.log').read_text(errors='ignore')
    results={};records={};values=[]
    for d in ds:
        audit(d,ref)
        p=home/d;z=np.load(p/'test.npz')
        repeat=(z['x']==z['c'][:,:1]).any(1)
        orig=np.load(Path('private/mbg-paper/FedDCSR/src')/(d+'-test.npy')).ravel()
        ranks={};params={};check={}
        for method in methods:
            if method!='stat':
                k='FedDCSR' if method=='dcsr' else method
                ranks[k]=rankinfo(read_np(home/method/(d+'_test.npy')))
                if method=='dcsr':
                    r=ranks[k][0]
                    check=dict(diff_count=int((r!=orig).sum()),max_diff=int(abs(r-orig).max()),
                               abs_delta=np.abs(metrics(r).mean(0)-metrics(orig).mean(0)).tolist())
                    print(d,'CPU replay',check,flush=True)
            ranks[method+'+local'],params[method]=compose(d,method)
        scores={'FedDCSR_archive':summary(metrics(orig),repeat)}
        fair={};ties={};views={}
        for k,(v,c,b) in ranks.items():
            scores[k]=summary(metrics(v),repeat)
            fair[k]=summary(b,repeat)
            ties[k]=dict(total=int((c>1).sum()),top10=int(((c>1)&(v<=10)).sum()))
            print(d,k,'strict',np.round(scores[k]['all'],4),'expected',np.round(fair[k]['all'],4),'novel',np.round(fair[k]['novel'],4),flush=True)
            records[d+'/'+k]=v;records[d+'/ties/'+k]=c
            views[k]=b
        values.append((z['ids'],repeat,views))
        results[d]=dict(scores=scores,expected=fair,params=params,ties=ties,check=check,n=len(repeat),repeat=int(repeat.sum()))
    for name,subset in [('mean','scores'),('tie_mean','expected')]:
        results[name]={k:{label:np.mean([results[d][subset][k][label] for d in ds],0).tolist() for label in ('all','novel')} for k in results[ds[0]][subset]}
        for k,v in results[name].items():
            print(name,k,'all',np.round(v['all'],4),'novel',np.round(v['novel'],4),flush=True)
    pairs=[('federated42','local42'),('federated42','FedDCSR'),('federated42+local','local42+local'),
           ('federated42+local','stat+local'),('federated42+local','dcsr+local'),('stat+local','FedDCSR')]
    pairs=[(a,b) for a,b in pairs if a in views and b in views]
    if pairs:results['paired_expected']=clustered(values,pairs)
    stem=home/('compare_ties_'+'_'.join(methods))
    stem.with_suffix('.json').write_text(json.dumps(results,indent=1))
    np.savez(stem.with_suffix('.npz'),**records)
if __name__=='__main__':
    import sys
    for d in ds:
        if not all((home/d/f'{t}_feat.npy').exists() for t in ['valid','test']):scores(d)
    report(sys.argv[1:])
