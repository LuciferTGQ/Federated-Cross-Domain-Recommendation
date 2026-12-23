"""Relearn a symmetric last-item control rather than only replacing the forward matrix."""
from refresh_equal import *
from readout import features,fit,rank,metrics as sampled_metrics
def refit():
    grid=[0,.25,.5,1,2,4]
    params={}
    curve=[]
    for d in dom:
        sel=[0,2,4]
        w=fit(features(d,'train')[:,:,sel])
        params[d]=w.tolist()
        x=features(d,'valid')[:,:,sel].astype('f')@w
        tag='silent' if corp=='douban' else 'localStream'
        local=[]
        for s in seeds:
            parent=out if corp=='douban' else (base if s==42 else base/'route/models')
            z=np.load(parent/(tag+str(s))/'valid.npz')[d]
            local.append([sampled_metrics(rank(z+a*x))[0] for a in grid])
        curve.append(local)
    params['valid']=np.mean(curve,0).tolist()
    params['alpha']=[grid[i] for i in np.argmax(params['valid'],axis=1)]
    return params
def evaluate(d,pars):
    us,q,last,c,z=panel(d,'test')
    fresh=rolling(d)
    cases={'old':train[d],'fixed':{u:a[-len(train[d][u]):] for u,a in fresh.items()},'roll':fresh}
    values={}
    a=np.array(pars['alpha'],'f')[:,None,None]
    w=pars[d]
    for key,hist in cases.items():
        h,g,f=incidence(d,hist)
        pop=np.log1p(h.sum(0).A1).astype('f2').astype('f')
        acc=[]
        for i in range(0,len(us),96):
            sl=slice(i,i+96)
            part=pop*w[0]+signal((q[sl]@g).toarray())*w[1]+signal(g[last[sl]].toarray())*w[2]
            score=np.stack([s[sl] for s in z])+a*part
            ii,jj=q[sl].nonzero()
            score[:,ii,jj]=-np.inf
            acc.append(ranks(score,c[sl]))
        values[key+'Undirected']=np.concatenate(acc,2)
    np.savez(work/f'{d}_refit.npz',**values)
    print(d,[(k,np.round((100/v).mean((1,2)),4)) for k,v in values.items()],flush=True)
if __name__=='__main__':
    params=refit()
    (dest/'symmetry.json').write_text(json.dumps(params,indent=1))
    for d in dom:evaluate(d,params);gc.collect()
