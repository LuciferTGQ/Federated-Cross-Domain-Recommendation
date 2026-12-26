"""Two nested rankings. At each prefix a receiver can defer to local.
Train on the signed change in inclusion at each cut, not next-item likelihood.
"""
from types import SimpleNamespace as NS
from scipy.special import expit
from scipy.optimize import minimize
import numpy as np
import rank_data as data
from sparse_summary import metrics

W=128
levels=np.arange(1,W+1)
reward=(1/levels+(levels<=10)+(levels<=10)/np.log2(1+levels))/3
value=-np.diff(reward)
def matrix(a,order):return np.take_along_axis(a,order,axis=1)
def construct(p,swap=False):
    v=p.wA if swap else p.A
    gf=p.wgate if swap else p.gate
    f=p.wfeature if swap else p.feature
    z=p.z;m=v.sum(2)
    order=np.lexsort((p.col,-(z+m)),axis=1)
    inv=np.empty_like(order);np.put_along_axis(inv,order,np.broadcast_to(levels-1,order.shape),axis=1)
    # A transferred prefix of size k is contained in the local prefix of size k+1
    # iff its largest (zero-based) local position does not exceed k.
    back=np.maximum.accumulate(order,1)[:,:-1]<=levels[:-1]
    forward=np.maximum.accumulate(inv,1)[:,:-1]<=levels[:-1]
    # A local item r that rose from r to q belongs to T_k \ L_k for q < k <= r.
    def changes(selected,x):
        a=x*selected
        return np.cumsum(matrix(a,order)-a,axis=1)[:,:-1]
    up=inv<np.arange(W)
    count=changes(up,1.)
    r,k=np.where(count>0);n=count[r,k]
    def difference(x):return changes(True,x)[r,k]/n
    dz=difference(z);dm=difference(m)
    # Estimate boundary mass by the sum of both sides' local probabilities.
    # The global score intercept cancels. No relevance label enters the solver.
    mass=changes(np.sign(np.arange(W)-inv),np.exp(z-z[:,0,None]))[r,k]
    mass=np.maximum(mass,1.e-10)
    d1=difference(v[:,:,0]);d2=difference(v[:,:,1])
    confidence=gf.sum(1)
    quality=np.sum(f[:,:,2:5]*gf[:,:,None],axis=1)/confidence[:,None].clip(min=1.e-8)
    history=np.column_stack((p.ctx,confidence,quality))
    width=(p.z[:,0]-p.z[:,9]).clip(min=.05)
    features=np.column_stack((np.log1p(10*dm.clip(min=0)),(-dz/dm.clip(min=1.e-8)).clip(0,1),
            np.log1p(k),np.log1p(n),np.minimum(d1,d2)/dm.clip(min=1.e-7),
            np.log1p(dm/m.std(1)[r].clip(min=.002)),width[r],history[r]))
    x=np.clip(features,-8,8)
    return NS(row=r,k=k,count=n,dm=dm,dz=dz,X=x,order=order,inv=inv,forward=forward,back=back,
              mass=mass,n=len(z),uid=p.uid)
def result(p,edges):
    # Rank computation only, called after the policy determines the nested sets.
    r=np.arange(len(p.y));before=p.y;after=edges.inv[r,before.clip(min=0)]
    return before,after
def observation(p,E,until):
    a,b=result(p,E);r=E.row;k=E.k
    flip=(b[r]<=k).astype(int)-(a[r]<=k)
    ok=(p.target_day[r]<until)&(a[r]>=0)&(flip!=0)
    return dict(X=E.X[ok],k=k[ok],y=(flip[ok]>0).astype(float),offset=(E.dm+E.dz)[ok],
                uid=p.uid[r[ok]],day=p.target_day[r[ok]],row=r[ok])
def fit(groups,mode):
    # Full-batch federated logistic regression. All likelihoods and gradients
    # are computed within each receiving domain. The server sums them.
    dim=groups[0][0]['X'].shape[1]
    cols={'margin':[0,1,2,3,4,5],'personal':list(range(dim)),'flat':list(range(dim)),
          'local':[0,1,2,3,4,5,6,7,8,9]}[mode]
    clients=[]
    counts=[]
    for h in groups:
        c={k:np.concatenate([x[k] for x in h]) for k in h[0]}
        k=c['k'];y=c['y'];x=c['X'][:,cols]
        # Ranking weight with a square-root stabilizer; discount is exact at inference.
        w=np.sqrt(value[k]) if mode!='flat' else np.ones(len(k))
        counts.append([len(np.unique(c['uid'])),len(y),int(sum(k==0)),int(sum(k==9)),int(y.sum())])
        clients.append((x,w,c['offset'],y))
    total=sum(w.sum() for _,w,_,_ in clients)
    avg=sum(w@x for x,w,_,_ in clients)/total
    sd=np.sqrt(sum(w@((x-avg)**2) for x,w,_,_ in clients)/total).clip(min=.03)
    # Cluster repeated flips by user when setting the effective sample size.
    n=sum(a[0] for a in counts)
    clients=[(np.column_stack((np.ones(len(x)),((x-avg)/sd).clip(-3,3))),
              w/total*n,o,y) for x,w,o,y in clients]
    reg=np.sqrt(max(1,n))
    def objective(b):
        cost=reg*(b@b)/2;grad=reg*b
        for X,w,offset,y in clients:
            z=X@b+offset
            cost+=w@(np.logaddexp(0,z)-z*y)
            grad+=X.T@(w*(expit(z)-y))
        return cost,grad
    ans=minimize(objective,np.zeros(len(cols)+1),jac=True,method='L-BFGS-B')
    if not ans.success:raise RuntimeError(ans.message)
    return dict(cols=cols,mu=avg.tolist(),sd=sd.tolist(),coef=ans.x.tolist(),counts=counts)
def predict(E,model):
    x=((E.X[:,model['cols']]-model['mu'])/model['sd']).clip(-3,3)
    w=np.array(model['coef'])
    return E.dm+E.dz+x@w[1:]+w[0]
def solve(E,net):
    # net is a vector of expected signed utilities for switching each set.
    # Dynamic programming ensures a valid permutation for every query.
    V=np.zeros((E.n,W-1));V[E.row,E.k]=value[E.k]*E.mass*net
    l=np.zeros(E.n);t=l+V[:,0]
    prev_l=np.zeros_like(E.back);prev_t=np.zeros_like(E.forward)
    for k in range(1,W-1):
        from_t=(t>l)&E.back[:,k-1]
        from_l=(l>=t)&E.forward[:,k-1]
        prev_l[:,k]=from_t;prev_t[:,k]=~from_l
        l,t=np.where(from_t,t,l),np.where(from_l,l,t)+V[:,k]
    use=np.empty_like(prev_l)
    use[:,-1]=t>l
    for k in range(W-2,0,-1):
        use[:,k-1]=np.where(use[:,k],prev_t[:,k],prev_l[:,k])
    return use
def rank(p,E,use):
    a,b=result(p,E)
    member=np.where(use,b[:,None]<levels[:-1],a[:,None]<levels[:-1])
    v=W-member.sum(1)
    return np.where(a>=0,v,p.base)
def policy(p,E,net):
    use=solve(E,net)
    return rank(p,E,use),use
def original(p,E):
    return np.where(p.y>=0,result(p,E)[1]+1,p.base)
