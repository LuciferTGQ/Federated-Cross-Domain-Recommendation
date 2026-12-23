"""Fit a conditional logit residual on January 2013 prefixes, freeze before validation."""
from route import *
from scipy.optimize import minimize
from scipy.special import logsumexp
from sparse_summary import CI
from collections import defaultdict
def residual(x,y):
    def obj(w):
        a=y+x@w.astype('f')
        z=logsumexp(a,1)
        e=np.exp(a-z[:,None]);e[:,0]-=1
        return float((z-a[:,0]).mean()+.001*w@w),np.einsum('bi,bij->j',e,x)/len(x)+.002*w
    return minimize(obj,np.zeros(x.shape[-1]),jac=True,method='L-BFGS-B',options={'maxiter':50}).x
def raw(d,part,perm=0):
    z=np.load(cache/f'{d}_{part}_{perm}.npz')
    return z['a'].astype('f'),z['u'],z['o']
def channels(a):
    return {'profile':a[:,:,3:5],'path':a[:,:,1:2],'joint':a[:,:,[1,3,4]],'order':a[:,:,1:5]}
def estimate(d):
    w=np.array(json.loads((out/'weights.json').read_text())[d]['direction'],'f')
    base_score=features(d,'train').astype('f')@w
    a,us,o=raw(d,'train')
    return {k:residual(v[o],base_score[o]).tolist() for k,v in channels(a).items()}
def input_scores(d,part):
    with np.load(out/('silent'+str(seeds[0]))/(part+'.npz')) as f:shape=f[d].shape
    local=np.load(out/(d+'_'+part+'_direction.npy'))
    raw=np.stack([np.load(out/('silent'+str(s))/(part+'.npz'))[d] for s in seeds])
    alpha=[json.loads((out/'readout.json').read_text())['silent'+str(s)]['direction']['alpha'] for s in seeds]
    return raw,np.asarray(alpha,'f')[:,None,None],local
def run(part,draws,variants,weights):
    db={}
    for d in dom:
        z,alpha,local=input_scores(d,part)
        y=z+alpha*local
        a,us,o=raw(d,part)
        def ranks(v):
            return 1+(v[:,:,1:]>v[:,:,:1]).sum(2)
        obs={'local':ranks(y)}
        for r in range(draws+1):
            v=channels(raw(d,part,r)[0])
            for k in variants:
                shift=v[k]@np.asarray(weights[d][k],'f')
                obs[k+str(r)]=ranks(y+alpha*shift)
        db[d]=obs
        np.savez(cache/f'{d}_{part}_scores{draws}.npz',u=us,o=o,**obs)
        print(d,round(o.mean(),2),[(k,round(np.mean(100/q),4),round(np.mean(100/q[:,o]),4)) for k,q in obs.items() if k=='local' or k.endswith('0')],flush=True)
    return db
if __name__=='__main__':
    part=sys.argv[1]
    params=export/'fit.json'
    if part=='valid':
        weights={d:estimate(d) for d in dom}
        params.write_text(json.dumps(weights,indent=1))
        for d in dom:print(d,[k+str(np.round(q,3)) for k,q in weights[d].items()])
    else:weights=json.loads(params.read_text())
    run(part,int(sys.argv[2]),sys.argv[3:],weights)
