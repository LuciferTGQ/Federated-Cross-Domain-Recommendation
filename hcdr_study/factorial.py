"""Keep the D calibration/weights fixed. Vary the backbone's communication and added messages independently."""
from measure import *
from summary import paired
from pack import here,os,tensor,freeze,torch
meta=json.loads(Path('hcdr_study/estimates.json').read_text())
cal=json.loads(Path('hcdr_study/calibration.json').read_text())
def src(scene):return here/'private'/('hcdr-v2-fkcb' if scene=='FKCB' else 'hcdr-v2')
@torch.no_grad()
def read_head(scene,d,j,tag,splits):
    home=src(scene)
    arm,seed=tag.split('-')
    weights=home if seed=='42' and arm=='DL' else (study/scene).resolve()
    p=home/'src'/'data'/(d+'_'+scene)
    shape=[int((p/('num_'+k+'.txt')).read_text()) for k in ['users','items']]
    # Only the shape is needed by the archived embedding extractor.
    os.chdir(home/'src')
    try:
        _,rating=freeze(scene,d,j,torch.empty(*shape,device='meta'),weights,tag)
    finally:os.chdir(here)
    result={}
    for split in splits:
        c=tensor(np.load(study/scene/'panels'/split/d/'ids.npy').astype('int64'))
        result[split]=torch.gather(rating,1,c).cpu().numpy()
    return result
def evaluate(scene):
    names=scenes[scene]
    splits=['valid','test']+(['clean'] if scene=='FKCB' else [])
    root=study/scene
    reports={s:{} for s in splits}
    for seed in seeds:
        for j,d in enumerate(names):
            w=meta[scene][d]
            dl=read_head(scene,d,j,f'DL-{seed}',splits)
            if seed==42:nhead=read_head(scene,d,j,'N-42',splits)
            for s in splits:
                p=root/'panels'/s/d
                def add(k,v):reports[s].setdefault(k,[]).append(metric(v))
                net=get(p,f'net-{seed}')
                pop,cos=get(p,'pop'),get(p,'cos')
                base=w['local'][0]*pop+w['local'][1]*cos
                c=cal[scene][str(seed)]['c']
                ext=sum(get(p,'e-'+source)*v for source,v in zip(w['sources'],w['coeff']))
                add('local',base+c*dl[s])
                add('backbone',base+c*net)
                add('messages',base+c*dl[s]+ext)
                add('both',base+c*net+ext)
                add('DL',cos+dl[s])
                if seed==42:
                    add('N42',nhead[s])
                    add('N42_cos',nhead[s]+cos)
                    add('D42',net+cos)
                    add('D42_pair',net)
                    add('cos42',cos)
    data={}
    for s,stored in reports.items():
        vals={k:np.stack(a).reshape(-1,len(names),len(a[0]),3) for k,a in stored.items()}
        n=vals['both'].shape[2]
        rng=np.random.default_rng(42)
        boot=np.stack([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(2000)])/n
        stats={k:(info(v) if len(v)==3 else dict(avg=rnd(v.mean((0,1,2))),domains=rnd(v.mean((0,2))))) for k,v in vals.items()}
        gaps={}
        for a,b in [('both','messages'),('messages','local'),('both','backbone'),('backbone','local'),
                    ('both','local'),('D42','N42'),('D42','N42_cos'),('N42_cos','N42'),('D42','D42_pair')]:
            gaps[a+' minus '+b]=paired(vals[a],vals[b],boot)
        gaps['interaction']=paired(vals['both']-vals['messages'],vals['backbone']-vals['local'],boot)
        data[s]=dict(scores=stats,gaps=gaps)
        if s=='test':
            print(scene,{k:np.round(v['avg'],3).tolist() for k,v in stats.items()})
    return data
if __name__=='__main__':
    for scene in sys.argv[1:] or list(scenes):
        y=evaluate(scene)
        Path('hcdr_study/factorial-'+scene+'.json').write_text(json.dumps(y,indent=1))
