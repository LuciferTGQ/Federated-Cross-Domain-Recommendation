"""Validation-only calibration, frozen for test and for corrected FKCB negatives."""
from measure import *
params=json.loads(Path('hcdr_study/estimates.json').read_text())
plan=Path('hcdr_study/calibration.json')
grid=[0.,1.,2.,4.]
def calibrate(scene):
    result={}
    for seed in seeds:
        scores=[]
        for d in scenes[scene]:
            p=study/scene/'panels'/'valid'/d
            pop,cos,net=(get(p,k) for k in ['pop','cos',f'net-{seed}'])
            a,b=params[scene][d]['local']
            scores.append([metric(a*pop+b*cos+c*net)[:,0].mean() for c in grid])
        y=np.mean(scores,0)
        result[str(seed)]=dict(mrr=rnd(y),c=grid[np.argmax(y)])
    print(scene,result)
    return result
def predict(scene,d,seed,p,src,e,null,raw,ref,add):
    meta=params[scene][d]
    assert src==meta['sources']
    pop,cos,net=(get(p,k) for k in ['pop','cos',f'net-{seed}'])
    u,v=meta['local']
    value=u*pop+v*cos
    r=value+choice[scene][str(seed)]['c']*net
    corr=e@np.array(meta['coeff'],np.float32)
    beta=get(study/scene,'beta-'+d).astype('float32')[:,None]
    sh=np.random.default_rng(seed+347).permutation(len(beta))
    equal=e.mean(-1)*meta['scale']
    random=sum(get(p,f'r-{s}-{seed}')*w for s,w in zip(src,meta['permuted'][seeds.index(seed)]))
    add('local_cal',value)
    add('cal',r)
    add('cal_no_net_source',value+corr)
    add('cal_equal',r+equal)
    add('cal_domain',r+corr)
    add('cal_personal',r+corr*beta)
    add('cal_wrong_person',r+corr*beta[sh])
    add('cal_wrong_source',r+random)
    add('cal_equal_personal',r+equal*beta)
    add('cal_simple',r+e.mean(-1))
if __name__=='__main__':
    if 'valid' in sys.argv:
        plan.write_text(json.dumps({s:calibrate(s) for s in scenes},indent=2))
    choice=json.loads(plan.read_text())
    run(sys.argv[1:],'conditional',predict)
