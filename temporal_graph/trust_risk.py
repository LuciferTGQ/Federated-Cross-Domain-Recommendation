"""Account-clustered uncertainty of the historical, regularized gate.
One standard error is an intervention rule, not a probability guarantee.
"""
from trust_fit import (np, setup, historical, merge, root, read, cd, old, write, logit, matrix,
    expit, contest, rate_controls, assign, json, sys)
def sandwich(h,users,c):
    X,y,w,num=h
    x=matrix(X,c['index'],c['mean'],c['scale'])
    if c['multi']:x*=X[:,1,None]
    w=w*(num/w.sum())
    prob=expit(logit(X,c))
    H=x.T@((w*prob*(1-prob))[:,None]*x)+np.eye(x.shape[1])*c['regularization']
    # Aggregate the scores of repeated candidates and returning users before squaring.
    inv=np.unique(users,return_inverse=True)[1]
    v=w*(prob-y)
    scores=np.stack([np.bincount(inv,weights=v*col) for col in x.T],1)
    scores-=scores.mean(0)
    a=np.linalg.solve(H,scores.T)
    return a@a.T
def uncertainty(X,c,S):
    x=matrix(X,c['index'],c['mean'],c['scale'])
    if c['multi']:x*=X[:,1,None]
    return np.sqrt(np.maximum(np.sum((x@S)*x,axis=1),0))
def fits(h,ids,old_cfg):
    return {k:{**old_cfg[k],'cov':sandwich(h,ids,old_cfg[k]).tolist()} for k in ('direct','margin','personal')}
def evaluate(p,cfg):
    r,X,slate=contest(p)
    dec={}
    for k,name in [('direct','risk'),('margin','risk_margin'),('personal','risk_scale')]:
        c=cfg[k]
        z=logit(X,c)
        se=uncertainty(X,c,c['cov'])
        dec[name]=z>se
    return r,X,slate,dec
def run(tags):
    dest=root/'risk';dest.mkdir(parents=True,exist_ok=True)
    records=[]
    for t in tags:
        for d in cd.clients[t]:
            for s in cd.seeds:
                h,ids=historical(setup(read(t,d,s,3)),True)
                for j in (4,5):
                    name=f'{t}_{d}_{s}_{j}'
                    c=fits(h,ids,json.loads((root/'first'/(name+'.json')).read_text()))
                    (dest/(name+'.json')).write_text(json.dumps(c))
                    p=setup(read(t,d,s,j))
                    r,X,slate,probs=evaluate(p,c)
                    for k,z in rate_controls(p,r,X,probs['risk']).items():probs['risk_'+k]=z
                    base=old(t,d,s,j,p)
                    obs=assign(p,base,r,probs)
                    np.savez(dest/(name+'.npz'),**obs,risk_random=probs['risk_random'],risk_stratified=probs['risk_stratified'])
                    for arm,g in probs.items():
                        sign=1/base['long10'][r]-1/base['lock'][r]
                        records.append([t,d,s,j,arm,len(p.y),h[3],len(r),g.sum(),int((sign>0).sum()),int((sign<0).sum()),
                                        g[sign>0].sum(),g[sign<0].sum()])
                    if j==4:
                        part,more=historical(p,True)
                        h=merge(h,part);ids=np.r_[ids,more]
            print(t,d,'done',flush=True)
    write(dest,'actions','data domain seed period arm n historical_hits contests open useful harmful open_useful open_harmful',records)
if __name__=='__main__':run(sys.argv[1:] or list(cd.clients))
