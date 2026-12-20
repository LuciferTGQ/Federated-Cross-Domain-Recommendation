"""Validation only. Matched 32-dimensional source descriptors under fixed downstream scoring."""
from pack import os,here,torch,train_matrix,ItemEvidence,freeze,derange
from measure import *
params=json.loads(Path('hcdr_study/estimates.json').read_text())
choice=json.loads(Path('hcdr_study/calibration.json').read_text())
def score(x,z,ids,perm):
    obj=ItemEvidence(x,z)
    null=ItemEvidence(x,z[perm])
    null.kappa=obj.kappa
    out=[[],[]]
    for a in range(0,len(ids),64):
        users=np.arange(a,min(a+64,len(ids)))
        c=ids[users]
        obs=x[users[:,None],c].toarray()
        for k,m in enumerate([obj,null]):out[k].append(m.score(users,c,obs))
    return np.stack([np.concatenate(v) for v in out])
@torch.no_grad()
def measure(scene):
    names=scenes[scene]
    home=here/'private'/('hcdr-v2' if scene=='BMM' else 'hcdr-v2-fkcb')
    xs={d:train_matrix(home/'src'/'data'/(d+'_'+scene)) for d in names}
    result={}
    for seed in seeds:
        views={}
        os.chdir(home/'src')
        try:
            for j,d in enumerate(names):
                z,rating=freeze(scene,d,j,torch.empty(*xs[d].shape,device='meta'),home,f'D-{seed}')
                del rating
                z=z-z.mean(0)
                _,v=torch.linalg.eigh(z.T@z)
                views[d]=(z@v[:,-32:]).cpu().numpy()
        finally:os.chdir(here)
        for d in names:
            p=study/scene/'panels'/'valid'/d
            x=xs[d]
            ids=get(p,'ids')
            src=[s for s in names if s!=d]
            m=params[scene][d]
            u,v=m['local']
            ref=u*get(p,'pop')+v*get(p,'cos')+choice[scene][str(seed)]['c']*get(p,'net-'+str(seed))
            svd=sum(get(p,'e-'+s) for s in src)/len(src)
            perm=derange(x.shape[0],seed)
            low,wrong=sum(score(x,views[s],ids,perm) for s in src)/len(src)
            for k,z in [('svd',svd),('low',low),('both',(svd+low)/2),('permuted',wrong)]:
                result.setdefault(k,[]).append(metric(ref+z))
    vals={k:info(np.stack(a).reshape(3,len(names),-1,3)) for k,a in result.items()}
    print(scene,{k:v['avg'] for k,v in vals.items()},flush=True)
    return vals
if __name__=='__main__':
    Path('hcdr_study/view-valid.json').write_text(json.dumps({s:measure(s) for s in scenes},indent=1))
