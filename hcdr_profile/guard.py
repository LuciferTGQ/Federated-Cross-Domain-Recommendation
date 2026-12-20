"""Exploratory amendment AFTER primary test. One validation decision per scene, no protected-depth search."""
from validate import *
from evaluate import pair

def scores(s,d,split,seed):
    pop,cos,net,e,r,delta=batch(s,d,split,seed)
    a,b,*w=learn[s][d]['cond']
    base=a*pop+b*cos+cal[s][str(seed)]['c']*net
    val=base+e@np.asarray(w,np.float32)
    return base,val
def hit(v):
    return (v[:,0]==v.max(1))/(v==v[:,0:1]).sum(1)
def fit_policy(s):
    deltas=[]
    for seed in seeds:
        for d in scenes[s]:
            b,v=scores(s,d,'valid',seed)
            deltas.append(100*(hit(v)-hit(b)))
    users=np.mean(deltas,axis=0)
    margin=float(users.mean()-1.96*users.std(ddof=1)/np.sqrt(len(users)))
    return dict(valid_change_top1=float(users.mean()),lower_bound=margin,protect=bool(margin<=0))
def protect(b,v):
    # No label access. Exact ties at the maximum remain tied.
    mx=v.max(1,keepdims=True)
    return np.where(b==b.max(1,keepdims=True),mx+1.,v)
def evaluate(s,split,rule):
    def predict(s,d,split,seed):
        b,v=scores(s,d,split,seed)
        yield 'base',b
        yield 'cond',v
        yield 'policy',protect(b,v) if rule['protect'] else v
        yield 'always',protect(b,v)
    a=run(s,split,predict)
    n=a['base'].shape[2]
    m=np.random.default_rng(2317).multinomial(n,np.full(n,1/n),size=3000).astype(float)
    return dict(scores={k:info(v) for k,v in a.items()},vs_base=pair(a['policy']-a['base'],m),vs_cond=pair(a['policy']-a['cond'],m))
if __name__=='__main__':
    plans={s:fit_policy(s) for s in scenes}
    print(plans,flush=True)
    dump('policy.json',plans)
    for split in ['valid','test','clean']:
        dump('guard-'+split+'.json',{s:evaluate(s,split,plans[s]) for s in scenes if split!='clean' or s=='FKCB'})
