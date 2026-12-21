"""Independent ranking audit across initialization variants, frozen candidate panels."""
from train_runs import *
import pickle
from types import SimpleNamespace
sys.path[:0]=[str(Path.cwd()/'hcdr_study'),str(old('FKCB',42)/'src')]
from measure import metric,rnd,get
import torch
from torch.nn.functional import normalize
from functools import lru_cache
torch.set_num_threads(3)
from models.hl_filter.hl_hf_model import HL_HF
grid=[0.,.05,.10,.25,.5,1.,2.,4.]
def write(path,x):path.write_text(json.dumps(x,indent=1),encoding='utf8')
@lru_cache()
def read(name):return json.loads(Path(name).read_text(encoding='utf8'))
def panels(scene,s,d,part):
    if scene=='FKCB':
        p=Path('private/hcdr-study/FKCB/panels')/part/d
        a,b,*w=read('hcdr_profile/learned.json')[scene][d]['cond']
        e=np.stack([get(p,'e-'+v) for v in ds[scene] if v!=d],-1)
        profile=e@np.array(w,dtype=np.float32)
        ids=get(p,'ids').astype(np.int64)
    else:
        p=Path('private/bmm-stability')/str(s)/'panels'/d/part
        params=read(f'bmm_stability/weights-{s}.json')[d]
        a,b=params['base']
        profile=get(p,'shrink-17')@np.array(params['profiles']['17']['shrink'],np.float32)
        f=old(scene,s)/'src'/'data'/(d+'_BMM')
        ids=np.column_stack([np.loadtxt(f/(part+'_data.txt'),dtype=np.int64)[:,1], np.load(f/(part+'_neg.npy'))])
    cos=get(p,'cos')
    return ids,cos,a*get(p,'pop')+b*cos,profile
def adjusted(scene,s,k,j,m):
    if k=='H':k='A'
    if k in ('D','E','F'):return m
    if k=='W':z=0.
    elif k=='A' and scene=='BMM':
        z=torch.from_numpy(np.load(checkpoint(scene,s,k).parent/'src'/'aligned.npy'))
    else:
        z=torch.from_numpy(np.load(home/scene/str(s)/'src'/f'{k}-{j}.npy'))
    a=m-m.mean(0,keepdim=True)
    w=a/a.square().mean().sqrt().clamp_min(1e-8)
    return w if k=='W' else (w+z)*(.5**.5)
@torch.no_grad()
def predict(scene,s,k,j):
    loc=old(scene,s)/'src'/'data'/(ds[scene][j]+'_'+scene)
    with open(loc/'prep_data'/'HL_HF_graph_data.pkl','rb') as f:
        a,b,m,_=pickle.load(f)
    p=checkpoint(scene,s,k)/'weights'/('domain_'+scene)/('FedHCDR_seed'+str(modelseed(scene,s)))/f'client{j}.pt'
    model=HL_HF(a.size(0),b.size(0),SimpleNamespace(cuda=False,gpu='0',n_rw=128))
    model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['model'])
    model.eval()
    a,b=a.cpu(),b.cpu()
    model.graph_convolution_lo(a,b,adjusted(scene,s,k,j,m.cpu()))
    model.graph_convolution_hi(a,b)
    u=normalize(model.lo_model.U_s)
    h=u@normalize(model.lo_model.V_s).T
    x=u-u.mean(0)
    g=x.T@x
    bio=dict(rank=float(g.trace().square()/g.square().sum()),common=float(h.mean(0).var()/h.var(1).mean()))
    h.add_(normalize(model.hi_model.U_e)@normalize(model.hi_model.V_e).T)
    return h.numpy(),bio
def scores(c,cos,base,h,e):
    yield 'raw',cos+h
    yield 'cal',base+c*h
    yield 'calP',base+c*h+e
    yield 'one',base+h
    yield 'oneP',base+h+e
    yield 'base',base
    yield 'baseP',base+e
def run(scene,s,k):
    key=f'{scene}-{s}-{k}'
    if (out/(key+'.json')).exists():return
    cache=home/scene/str(s)/'scores'
    cache.mkdir(parents=True,exist_ok=True)
    parts=['valid','test']+(['clean'] if scene=='FKCB' else [])
    geometry={}
    curves=[]
    for j,d in enumerate(ds[scene]):
        h,geometry[d]=predict(scene,s,k,j)
        for part in parts:
            ids,cos,base,e=panels(scene,s,d,part)
            hh=np.take_along_axis(h,ids,1)
            np.save(cache/f'{k}-{d}-{part}.npy',hh)
            if part=='valid':
                curves.append([metric(base+t*hh).mean(0) for t in grid])
        del h
    macro=np.mean(curves,0)
    c=grid[np.argmax(macro[:,0])]
    result=dict(scene=scene,s=s,kind=k,training=stats(checkpoint(scene,s,k)),domains=ds[scene],
                geometry=geometry,grid=grid,val_curve=rnd(macro),c=c)
    for part in parts:
        by={}
        for d in ds[scene]:
            _,cos,base,e=panels(scene,s,d,part)
            h=get(cache,f'{k}-{d}-{part}')
            for name,y in scores(c,cos,base,h,e):
                by.setdefault(name,[]).append(metric(y))
            if scene=='FKCB' and k=='D':
                prev=read('hcdr_study/calibration.json')[scene][str(s)]['c']
                by.setdefault('historicalP',[]).append(metric(base+prev*h+e))
        np.savez_compressed(cache/f'{k}-{part}.npz',**by)
        result[part]={key:dict(avg=rnd(np.mean(v,(0,1))),domains=rnd(np.mean(v,1))) for key,v in by.items()}
    write(out/(key+'.json'),result)
    print(key,'c',c,'valid raw/cal/calP',[(t,result['valid'][t]['avg'][0]) for t in ['raw','cal','calP']],flush=True)
if __name__=='__main__':
    for task in sys.argv[1:]:
        scene,s,k=task.split('-')
        s=int(s)
        p=checkpoint(scene,s,k)/'run.json'
        if not p.exists():raise FileNotFoundError(p)
        if json.loads(p.read_text())['exit']:raise RuntimeError(p)
        run(scene,s,k)
