"""Condition historical source credit on prefix quality and proposed list changes.
Use a regularized signed-gain regression, independently for admission and order.
"""
from credit_policy import *
profile=root/'profiles'
def design(p,swapped=False):
    features=p.swapped_features if swapped else p.features
    votes=p.B if swapped else p.A
    prior=local_top(p.z,p.col)
    idx=prior[:,:,None]
    top=np.take_along_axis(votes,idx,axis=1)
    # Scale-free direction of the challenge to the current winner / near-boundary items.
    lo=np.take_along_axis(votes,np.lexsort((p.col,-p.z),axis=1)[:,10:20,None],axis=1)
    first=np.tanh(top[:,0]-top[:,1:].mean(1))
    boundary=np.tanh(top[:,5:].mean(1)-lo.mean(1))
    return np.concatenate([features,first[:,:,None],boundary[:,:,None]],axis=2)
def learn(p,use_context=True):
    h=gains(p,True)[:,:3]
    X=design(p)[p.prior[p.ix]]
    # Use only the recipient's earlier resolved queries. Dominant outlier utilities
    # increase the ridge penalty. No pooling of labels between different clients.
    if not use_context:X=X[:,:,:2]
    model=[]
    for k in range(3):
        g=h[:,k,:].ravel()
        x=X.reshape(len(g),-1)
        a=abs(g)
        if x.shape[1]>2:
            mean=np.average(x[:,2:],weights=a+1.e-12,axis=0)
            scale=np.maximum(np.sqrt(np.average((x[:,2:]-mean)**2,weights=a+1.e-12,axis=0)),.05)
        else:mean=scale=np.empty(0)
        t=np.column_stack([x[:,:2],((x[:,2:]-mean)/scale).clip(-3,3)])
        reg=np.linalg.norm(g)*np.sqrt(t.shape[1]/2.)+1.e-8
        coeff=np.linalg.solve((t*a[:,None]).T@t+reg*np.eye(t.shape[1]),t.T@g)
        model.append(dict(mean=mean.tolist(),scale=scale.tolist(),beta=coeff.tolist(),penalty=reg))
    return model
def project(X,c):
    a=np.array(c['beta'])
    x=X[:,:,:len(a)]
    z=np.concatenate([x[:,:,:2],((x[:,:,2:]-c['mean'])/c['scale']).clip(-3,3)],axis=2)
    return np.clip(1+z@a,0,1)
def evaluate(p,cfg,swap=False):
    x=design(p,swap)
    votes=p.B if swap else p.A
    return [np.einsum('nks,ns->nk',votes,project(x,c)) for c in cfg]
def main():
    profile.mkdir(exist_ok=True)
    for t in clients:
        for d in clients[t]:
            for s in runs(t):
                first=learn(get(t,d,s,3))
                for j in (4,5):
                    file=profile/f'{t}_{d}_{s}_{j}.npz'
                    if file.exists():continue
                    p=get(t,d,s,j);prev=get(t,d,s,j-1)
                    current=first if j==4 else learn(prev)
                    a,b,c=evaluate(p,current)
                    z=np.zeros_like(a)
                    obs=dict(personal=locked(p,a,b),personal_free=deploy(p,a,b),
                        personal_admit=deploy(p,a,z),personal_order=locked(p,z,b),
                        personal_shared=locked(p,c,c),personal_constant=locked(p,*evaluate(p,learn(prev,False))[:2]),
                        personal_static=locked(p,*evaluate(p,first)[:2]),
                        personal_swap=locked(p,*evaluate(p,current,True)[:2]))
                    file.with_suffix('.json').write_text(json.dumps(current,indent=1))
                    np.savez(file,**obs)
if __name__=='__main__':main()
