"""Past-only behavior summaries. Fit temporal preferences on train prefixes, never test data."""
from flow_data import *
from scipy.optimize import minimize
from scipy.special import logsumexp
def style(d,j):
    t=times[j]
    data=rolling(d) if j==4 else train[d]
    n=int((root/d/'num_items.txt').read_text())
    u,i,day=np.array([(k,a,t-r) for k,v in data.items() for a,r in v if r<t]).T
    count=np.bincount(i,minlength=n)
    mass=np.bincount(i,weights=np.exp2(-day/365),minlength=n)
    # Leave each event out of the corresponding item statistics.
    pop=np.log(count[i]);trend=np.log((mass[i]-np.exp2(-day/365)+1)/(count[i]+1))
    total=len(idmap)
    length=np.bincount(u,minlength=total)
    valid=length>0
    recency=np.full(total,10**7)
    np.minimum.at(recency,u,day)
    def mean(w):return np.bincount(u,weights=w,minlength=total)/np.maximum(length,1)
    feat=np.stack([np.log1p(length),np.log1p(recency),mean(np.log1p(day)),mean(pop),mean(trend),mean(day<=90)],1)
    feat=(feat-feat[valid].mean(0))/feat[valid].std(0).clip(min=.01)
    feat[~valid]=0
    return feat.clip(-2.5,2.5).astype('f'),length
def user_data(j):
    z={d:style(d,j) for d in dom}
    for d in dom:
        p=flow/f'{d}{j}'
        L=z[d][0]
        a=np.column_stack([np.ones(len(L)),L])
        resid=np.zeros_like(L)
        wrong=np.zeros_like(L)
        n=np.zeros(len(L))
        for s in dom:
            if s==d:continue
            E,l=z[s]
            active=(l>0)&(z[d][1]>0)
            proj=np.linalg.solve(a[active].T@a[active]+16*np.eye(a.shape[1]),a[active].T@E[active])
            eps=(E-a@proj).clip(-3,3)*active[:,None]
            # For controls, swap messages among same-length active accounts.
            shuf=E.copy()
            for h in np.unique(l[active]):
                ix=np.where(active&(l==h))[0]
                shuf[ix]=E[np.roll(ix,1)]
            wrong+=(shuf-a@proj).clip(-3,3)*active[:,None]
            resid+=eps
            n+=active
        uid=np.load(p/'panel.npz')['uid']
        np.savez(p/'rhythm.npz',local=L[uid],extra=(resid/n.clip(min=1)[:,None])[uid].astype('f'),
                 shuffled=(wrong/n.clip(min=1)[:,None])[uid].astype('f'))
def learn(d):
    # One shared weight per user feature and item signal. Candidate zero is the outcome.
    data=[]
    for j in (1,2):
        p=flow/f'{d}{j}'
        f=np.load(p/'rhythm.npz')
        X=np.concatenate([np.load(p/'readout.npy'),np.load(p/'time.npy')],2).astype('f')
        data.append((X,f['local'],f['extra']))
    X,L,E=[np.concatenate(t,0) for t in zip(*data)]
    def fit(bias,Z,cols,penalty):
        v=X[:,:,cols].copy()
        def loss(w):
            w=w.reshape(len(Z[0]),-1)
            y=bias+np.einsum('bik,bk->bi',v,(Z@w).astype('f'))
            s=logsumexp(y,1)
            e=np.exp(y-s[:,None]);e[:,0]-=1
            g=Z.T@np.einsum('bi,bik->bk',e,v)/len(y)+penalty*w
            return np.mean(s-y[:,0],dtype='d')+.5*penalty*np.sum(w*w),g.ravel()
        w=minimize(loss,np.zeros(Z.shape[1]*len(cols)),method='L-BFGS-B',jac=True,options=dict(maxiter=45)).x
        r=np.zeros((Z.shape[1],X.shape[2]),'f')
        r[:,cols]=w.reshape(Z.shape[1],-1)
        return r
    a=np.asarray(json.loads((export/'calendar.json').read_text())[d],'f')
    u=fit(X@a,L,[0,2,3,5,6],.05)
    s=fit(X@a+np.einsum('bi,bki->bk',L@u,X),E,[0,2,3,5,6],.1)
    sym=fit(0,np.ones((len(X),1),'f'),[0,1,3,5,6],.002)
    forward=fit(0,np.ones((len(X),1),'f'),list(range(9)),.002)
    return dict(local=u.tolist(),extra=s.tolist(),symmetric=sym[0].tolist(),forward=forward[0].tolist())
if __name__=='__main__':
    for j in [1,2,3,4]:user_data(j)
    report={d:learn(d) for d in dom}
    (export/'rhythm.json').write_text(json.dumps(report,indent=1))
    for d,entries in report.items():print(d,np.round(entries['forward'],3))
