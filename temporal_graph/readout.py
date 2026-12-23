"""Causal supervised readout on frozen HCDR. Fit source contributions on training prefixes only."""
from prefix_panel import *
from scipy.optimize import minimize
from scipy.special import logsumexp
import sys
sets={'unordered':[0,2],'direction':[0,2,3,4,5],'clock':list(range(6)),'cross':list(range(11))}
def features(d,part):return np.load(out/(d+'_'+part+'_signals.npy'),mmap_mode='r')
def fit(X):
    # Convex conditional logit. Candidate zero is the observed next item.
    x=X.astype('f')
    def objective(w):
        score=x@w.astype('f')
        l=logsumexp(score,1)
        err=np.exp(score-l[:,None]);err[:,0]-=1
        return float((l-score[:,0]).mean()+.001*(w@w)),np.einsum('ij,ijk->k',err,x)/len(x)+.002*w
    res=minimize(objective,np.zeros(x.shape[-1]),method='L-BFGS-B',jac=True,options={'maxiter':60})
    return res.x.astype('f')
def project(z,w):
    a=np.zeros(z.shape[:2],'f')
    for i in np.flatnonzero(w):a+=z[:,:,i].astype('f')*w[i]
    return a
def rank(z):
    return 1+(z[:,1:]>z[:,:1]).sum(1)
def metrics(r):
    return np.array([np.mean(1/r),np.mean(r<=10),np.mean((r<=10)/np.log2(1+r))])*100
def train():
    weights={}
    for d in dom:
        a=features(d,'train')
        weights[d]={}
        for name,cols in sets.items():
            w=np.zeros(11,'f');w[cols]=fit(a[:,:,cols]);weights[d][name]=w.tolist()
            print(d,name,w.round(3),flush=True)
    (out/'weights.json').write_text(json.dumps(weights))
def predict(weights,part,names):
    for d in dom:
        a=features(d,part)
        for name in names:
            w=np.array(weights[d]['cross' if name=='cut' else name])
            if name=='cut':w[6:]=0
            dest=out/(d+'_'+part+'_'+name+'.npy')
            np.save(dest,project(a,w))
def combine(tags):
    report={}
    grid=[0,.25,.5,1,2,4]
    for tag in tags:
        p=base/tag
        if not p.exists():p=out/tag
        if not (p/'done.json').exists():continue
        report[tag]={}
        def scores(d,part,k):return np.load(out/(d+'_'+part+'_'+k+'.npy'),mmap_mode='r')
        for part in ('valid','test'):
            with np.load(p/(part+'.npz')) as f:
                z={d:f[d] for d in dom}
            for name in [*sets,'cut']:
                entry=report[tag].setdefault(name,{})
                if part=='valid':
                    if name=='cut':entry['alpha']=report[tag]['cross']['alpha']
                    else:
                        val=[np.mean([metrics(rank(z[d]+a*scores(d,part,name)))[0] for d in dom]) for a in grid]
                        entry.update(alpha=grid[np.argmax(val)],curve=val)
                a=entry['alpha']
                ranks={d:rank(z[d]+a*scores(d,part,name)) for d in dom}
                entry[part]=[metrics(ranks[d]).tolist() for d in dom]
                if part=='test':np.savez(out/(tag+'_'+name+'_ranks.npz'),**ranks)
        print(tag,[(k,r['alpha'],*[round(np.mean(r[s],0)[0],4) for s in ['valid','test']]) for k,r in report[tag].items()],flush=True)
    return report
if __name__=='__main__':
    if 'fit' in sys.argv:
        train()
        w=json.loads((out/'weights.json').read_text())
        for part in ['valid','test']:predict(w,part,[*sets,'cut'])
    tags=[t for t in sys.argv[1:] if t!='fit']
    fn=out/'readout.json'
    old=json.loads(fn.read_text()) if fn.exists() else {}
    old.update(combine(tags))
    fn.write_text(json.dumps(old))
