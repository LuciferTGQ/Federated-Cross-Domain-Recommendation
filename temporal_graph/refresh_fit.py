"""Full-catalog and top-of-list conditional residuals. Train only on historical next events."""
from refresh_equal import *
from scipy.optimize import minimize
from scipy.special import logsumexp
def context(d,t,h):
    return [pair(d,s,t,h) for s in dom if s!=d]
def pair(d,s,t,h):
    z=np.load(base/'route'/f'{s}_{t}_factor.npy')
    # Every local target interaction counts in the support denominator.
    return z,((h.T@z)/np.sqrt(h.sum(0).A1[:,None]+4)).T.copy()
def signalX(ch,u):
    return np.stack([(8*(v[u]@a)).astype('f2').astype('f') for v,a in ch],-1)
def fit_full(d):
    start=time.time()
    old=train[d]
    hist={u:[p for p in a if p[1]<cut] for u,a in old.items()}
    hist={u:a for u,a in hist.items() if a}
    H=matrix(d,cut)[0]
    h,g,f=incidence(d,hist)
    us,hist,c=queries(d,H,'train')
    freq=H.sum(0).A1
    w=weights(d);n=len(freq)
    q=sp.csr_matrix((np.ones(sum(map(len,hist)),'f'),np.concatenate(hist),np.cumsum([0]+list(map(len,hist)))),shape=(len(hist),n))
    last=np.array([a[-1] for a in hist])
    ch=context(d,cut,H)
    overlap=sum(np.linalg.norm(z[us],axis=1) for z,_ in ch)>0
    us,q,last,target=us[overlap],q[overlap],last[overlap],c[overlap,0]
    # Float32 memmap, streamed by row to cap working set.
    fn=work/(d+'_training.bin')
    panel0=np.memmap(fn,mode='w+',dtype='f',shape=(len(us),n,3))
    hard=[]
    for i in range(0,len(us),96):
        sl=slice(i,i+96);r=np.arange(len(us[sl]))
        L=np.log1p(freq)[None,:]*w[0]+signal((q[sl]@g).toarray())*w[2]+signal((q[sl]@f).toarray())*w[3]+signal(g[last[sl]].toarray())*w[4]+signal(f[last[sl]].toarray())*w[5]
        L[q[sl].nonzero()]=-1e5;L[:,freq==0]=-1e5
        x=signalX(ch,us[sl])
        v=np.concatenate([L[:,:,None],x],2)
        top=np.argpartition(-L,99,axis=1)[:,:100]
        yes,k=np.where(top==target[sl,None])
        if len(yes):
            tmp=v[yes[:,None],top[yes]]
            tmp[np.arange(len(k)),0],tmp[np.arange(len(k)),k]=tmp[np.arange(len(k)),k].copy(),tmp[:,0].copy()
            hard.append(tmp)
        v[r,0],v[r,target[sl]]=v[r,target[sl]].copy(),v[:,0].copy()
        panel0[sl]=v
    def solve(a):
        def loss(w):
            ll=0;grad=np.zeros(2)
            for i in range(0,len(a),192):
                b=a[i:i+192]
                score=b[:,:,0]+np.float32(w[0])*b[:,:,1]+np.float32(w[1])*b[:,:,2]
                l=logsumexp(score,axis=1)
                ll+=np.sum(l-score[:,0],dtype='d')
                e=np.exp(score-l[:,None]);e[:,0]-=1
                grad+=np.einsum('ij,ijk->k',e,b[:,:,1:],dtype='d')
            return ll/len(a)+.001*w@w,grad/len(a)+.002*w
        return minimize(loss,np.zeros(2),method='L-BFGS-B',jac=True,bounds=[(0,None)]*2,options={'maxiter':30,'ftol':1e-7}).x.tolist()
    data=np.concatenate(hard)
    res=dict(users=len(us),headUsers=len(data),catalog=solve(panel0),head=solve(data),profile=json.loads(Path('temporal_graph/routing',corp+'_pathgate.json').read_text())[d]['profile'])
    panel0._mmap.close()
    del panel0
    fn.unlink()
    print(d,res,'sec',round(time.time()-start,1),flush=True)
    return res
if __name__=='__main__':
    pars={}
    for d in dom:pars[d]=fit_full(d);gc.collect()
    (dest/(corp+'_fit.json')).write_text(json.dumps(pars,indent=1))
