"""Frozen inference with validation-only coefficients, label-blind score standardisation."""
from sequence import *
def norm(x):
    return (x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(min=1e-4)
def add(x,y,a):
    return [i+a*j for i,j in zip(x,y)]
def valid(x):
    return np.mean([stats(i)[0] for i in x])
def choose(x,y):
    return float(max([0,.125,.25,.5,1,2],key=lambda a:valid(add(x,y,a))))
def rank(x):
    return [1+(v[:,1:]>v[:,:1]).sum(1) for v in x]
def run(name):
    p=out/name
    res={}
    def seq(part):
        with np.load(p/(part+'.npz')) as f:return [norm(f[d]) for d in dom]
    v,t=seq('valid'),seq('test')
    def panel(k,part):return [panels[part][d][k] for d in dom]
    g,h=[panel('graph',s) for s in ['valid','test']]
    a=choose(v,g)
    u,w=add(v,g,a),add(t,h,a)
    b=choose(u,panel('cross','valid'))
    c=lambda x:add(x,panel('cross','test'),b)
    test={'sequence':t,'graph':w,'aligned':c(w),'shuffled':add(w,panel('shuf','test'),b)}
    if (p/'reverse.npz').exists():test['reverse']=c(add(seq('reverse'),h,a))
    for k,q in test.items():
        vals=np.array([stats(z) for z in q])
        res[k]=vals.tolist()
        np.savez(p/(k+'-ranks.npz'),**dict(zip(dom,rank(q))))
    res.update(local_coeff=a,cross_coeff=b,val_graph=valid(u),val_full=valid(add(u,panel('cross','valid'),b)))
    print(name,a,b,'valid',round(valid(v),3),round(res['val_graph'],3),round(res['val_full'],3),'test',[(k,np.mean(res[k],0).round(3).tolist()) for k in test],flush=True)
    (p/'combo.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':
    panels={s:{d:{k:norm(z[k]) for k in ['graph','cross','shuf']} for d in dom for z in [np.load(out/(d+s+'.npz'))]} for s in ['valid','test']}
    for key in sys.argv[1:]:run(key)
