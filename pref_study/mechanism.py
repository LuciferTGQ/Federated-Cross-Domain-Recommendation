"""Does correct source identity still matter for the item-profile increment?
This control changes query identities at inference only. No refitting."""
from eval_runs import *
def wrong(scene,s,part,d,ids):
    if scene=='FKCB':
        return get(Path('private/hcdr-profile/FKCB')/part/d,f'new-wrong-{s}')
    folder=old(scene,s)/'src'/'data'
    q=read(f'bmm_stability/weights-{s}.json')[d]
    x=train_matrix(folder/(d+'_BMM'))
    w=q['profiles']['17']['shrink']
    from item_evidence import ItemEvidence
    y=0.
    for j,g in enumerate(k for k in ds[scene] if k!=d):
        a=train_matrix(folder/(g+'_BMM'))
        m=ItemEvidence(x,source_view(a))
        z=m.z[perm(a,527)]
        dot=np.take_along_axis(z@m.sums.T,ids,axis=1)
        den=m.count[ids]+m.kappa
        y=y+float(w[j])*(dot/den-.5*m.sq[ids]/den**2)
    return y
def corr(x,y):
    a=x-x.mean(1,keepdims=True)
    b=y-y.mean(1,keepdims=True)
    return float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()))
def run_id(scene,s,part):
    path=home/scene/str(s)/'scores'
    changes={}
    similarity=[]
    for d in ds[scene]:
        ids,_,base,e=panels(scene,s,d,part)
        z=wrong(scene,s,part,d,ids)
        scores={}
        for k in 'DATS':
            h=get(path,f'{k}-{d}-{part}')
            c=read(out/f'{scene}-{s}-{k}.json')['c']
            scores[k]=c*h
            changes.setdefault(k,[]).append(metric(base+c*h+e)-metric(base+c*h+z))
        top=np.argpartition(-base,19,axis=1)[:,:20]
        a=scores['A']-scores['D']
        left=lambda x:np.take_along_axis(x,top,1)
        similarity.append([corr(a,e),corr(a,z),corr(left(a),left(e)),corr(left(a),left(z))])
    return np.asarray(similarity),{k:np.asarray(v) for k,v in changes.items()}
def report(scene,seeds,part):
    y=[run_id(scene,s,part) for s in seeds]
    result={'correlation':rnd(np.stack([v[0] for v in y]).mean((0,1)))}
    for k in 'DATS':
        gap=np.stack([v[1][k] for v in y])
        avg=gap.mean((0,1))
        n=len(avg)
        b=np.random.default_rng(413).multinomial(n,np.full(n,1/n),size=3000)/n
        result[k]=dict(avg=rnd(avg.mean(0)),per_run=rnd(gap.mean((1,2))),domains=rnd(gap.mean((0,2))),ci=rnd(np.quantile(b@avg,[.025,.975],0)))
    print(scene,part,result['correlation'],result['A']['avg'],flush=True)
    return result
if __name__=='__main__':
    for scene in sys.argv[1:]:
        write(out/f'identity-{scene}.json',{part:report(scene,[42,2026],part) for part in (['test','clean'] if scene=='FKCB' else ['test'])})
