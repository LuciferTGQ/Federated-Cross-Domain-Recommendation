from check_net import *
def hit(v):
    return (v[:,0]==v.max(1))/(v==v[:,0:1]).sum(1)
def score(s,d,part):
    _,base,*_=inputs(s,d,part)
    yield 'base',base
    p=panel(s,d,part)
    w=read(f'weights-{s}')[d]['profiles']
    for v in views:
        for typ in ['mean','shrink']:
            e=load(p,f'{typ}-{v}')@np.array(w[str(v)][typ],np.float32)
            yield f'{typ}-{v}',base+e
def estimate(s,part,rules=None):
    per={}
    for d in domains:
        for k,v in score(s,d,part):
            if k=='base':base=v
            if rules is None:
                per.setdefault(k,[]).append(hit(v))
            else:
                per.setdefault(k,[]).append(metric(v))
                if k.startswith('shrink'):
                    guard=np.where(base==base.max(1,keepdims=True),v.max(1,keepdims=True)+1.,v) if rules[k] else v
                    per.setdefault(k.replace('shrink','guard'),[]).append(metric(guard))
    if rules is None:
        decisions={}
        for k,g in per.items():
            z=np.mean(np.asarray(g)-per['base'],0)
            decisions[k]=bool(z.mean()<=1.96*z.std(ddof=1)/np.sqrt(len(z)))
        return decisions
    return {k:np.stack(v) for k,v in per.items()}
def summarize(a):
    result={}
    rng=np.random.default_rng(413)
    n=a[0]['base'].shape[1]
    draws=rng.multinomial(n,np.full(n,1/n),size=3000)/n
    for typ in ['mean','shrink','guard']:
        y=np.stack([[v[f'{typ}-{seed}']-v['base'] for seed in views] for v in a])
        dif=y.mean((2,3))
        per=draws@y.mean((0,1,2))
        result[typ]=dict(avg=rnd(dif.mean((0,1))),by_split=rnd(dif.mean(1)),
            by_view=rnd(dif.mean(0)),by_domain=rnd(y.mean((0,1,3))),
            paired_95=rnd(np.quantile(per,[.025,.975],axis=0)),wins=(dif>0).sum((0,1)).tolist(),
            within_split_range=rnd(np.ptp(dif,axis=1)))
    return result
if __name__=='__main__':
    rules={s:estimate(s,'valid') for s in splits}
    save('guard',rules)
    runs=[]
    report={}
    for s in splits:
        a=estimate(s,'test',rules[s])
        np.savez_compressed(target/str(s)/'profile-metrics.npz',**a)
        runs.append(a)
        report[s]={k:dict(avg=rnd(v.mean((0,1))),domains=rnd(v.mean(1))) for k,v in a.items()}
        print(s,{k:np.round(v.mean((0,1)),3).tolist() for k,v in a.items()},flush=True)
    save('profiles',dict(by_run=report,all=summarize(runs),fresh=summarize(runs[1:])))
