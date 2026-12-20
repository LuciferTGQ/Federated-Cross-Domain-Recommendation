"""Complementary evidence from target co-consumers only. No source item ID is used by a target."""
from fit import weighted_fit,derange,tensor,torch,train_matrix,source_view,whiten,perf_counter
from measure import *
from torch.nn.functional import normalize

def context(x):
    # Same partition as the first experiment.
    rng=np.random.default_rng(413)
    n,m=x.shape
    draws=[rng.choice(x.indices[i:j],size=min(j-i,8),replace=False) for i,j in zip(x.indptr[:-1],x.indptr[1:])]
    for j in range(8):
        users=np.array([u for u,h in enumerate(draws) if len(h)>j])
        if not len(users):break
        pos=np.array([draws[u][j] for u in users])
        neg=rng.integers(m,size=(len(users),99))
        while True:
            bad=x[users[:,None],neg].toarray()>0
            if not bad.any():break
            neg[bad]=rng.integers(m,size=bad.sum())
        yield tensor(users),tensor(np.column_stack([pos,neg]))
def sim(z):
    h=normalize(z,dim=1)
    return h@h.T
def features(x,u,c,bank):
    f=x.sum(0).clamp_min(1)
    b=x/f.sqrt()
    k=b@x.T
    k.fill_diagonal_(0)
    def pick(y):return y[u[:,None],c]
    strength=pick(k@b)
    out=[]
    # Derivative of the log co-occurrence score under an exponential tilt of k.
    for s in [sim(b)]+bank:
        h=k*s
        avg=h.sum(1,keepdim=True)/k.sum(1,keepdim=True).clamp_min(1e-8)
        out.append((pick(h@b)-avg[u]*strength)/(.03+strength))
    return (.03+strength).log().cpu().numpy(),torch.stack(out,-1).cpu().numpy()
def design(z,mode):
    if mode=='in_domain':return z[:,:,:1]
    if mode=='conditioned':return z[:,:,1:]
    if mode=='full':return z
    if mode=='tied':return z[:,:,1:].mean(-1,keepdims=True)
    raise KeyError(mode)
@torch.no_grad()
def main(scene,split):
    path=study/scene
    names=scenes[scene]
    base=Path('private/hcdr-v2'+('-fkcb' if scene=='FKCB' else ''))/'src'/'data'
    xs={d:train_matrix(base/(d+'_'+scene)) for d in names}
    sources={s:sim(tensor(whiten(source_view(x)))) for s,x in xs.items()}
    out=Path('hcdr_study')/('neighbors-'+scene+'.json')
    params={} if split=='valid' else json.loads(out.read_text())
    meta=json.loads(Path('hcdr_study/estimates.json').read_text())[scene]
    cal=json.loads(Path('hcdr_study/calibration.json').read_text())[scene]
    scores={}
    modes=['in_domain','conditioned','full','tied']
    for d,x in xs.items():
        n=x.shape[0]
        src=[s for s in names if s!=d]
        real=[sources[s] for s in src]
        a=tensor(x.toarray())
        if split=='valid':
            data=[]
            for u,c in context(x):
                train=a.clone()
                train[u,c[:,0]]=0.
                data.append(features(train,u,c,real))
                del train
            off,z=map(np.concatenate,zip(*data))
            params[d]={m:weighted_fit(design(z,m),off).tolist() for m in modes}
            del data,off,z
        w={k:np.array(v,dtype=np.float32) for k,v in params[d].items()}
        p=path/'panels'/split/d
        c=tensor(np.load(p/'ids.npy').astype('int64'))
        u=torch.arange(n,device='cuda')
        _,z=features(a,u,c,real)
        cos=get(p,'cos')
        pop=get(p,'pop')
        coeff=meta[d]
        head=coeff['local'][0]*pop+coeff['local'][1]*cos+sum(get(p,'e-'+s)*v for s,v in zip(src,coeff['coeff']))
        for seed in seeds:
            def add(k,v):scores.setdefault(k,[]).append(metric(v))
            net=get(p,'net-'+str(seed))
            pred=head+cal[str(seed)]['c']*net
            perm=tensor(derange(n,seed))
            _,null=features(a,u,c,[b[perm][:,perm] for b in real])
            for mode in modes:add(mode,cos+design(z,mode)@w[mode])
            change=z[:,:,1:]@w['conditioned']
            noise=null[:,:,1:]@w['conditioned']
            add('permuted',cos+noise)
            add('with_D',cos+net+change)
            add('with_cal',pred+change)
            add('with_cal_null',pred+noise)
            add('with_cal_local',pred+z[:,:,:1]@w['in_domain'])
            del null
        del z,a
    if split=='valid':out.write_text(json.dumps(params,indent=1))
    result={}
    for k,q in scores.items():
        y=np.stack(q).reshape(len(names),3,-1,3).transpose(1,0,2,3)
        result[k]=info(y)
        np.save(path/('pred-'+split)/('near_'+k+'.npy'),y)
        print(scene,split,k,np.round(y.mean((0,1,2)),3),np.round(y.mean((0,2))[:,0],3),flush=True)
    return result
if __name__=='__main__':
    for split in sys.argv[1:]:
        obj={scene:main(scene,split) for scene in scenes if split!='clean' or scene=='FKCB'}
        Path('hcdr_study/neighbors-'+split+'.json').write_text(json.dumps(obj,indent=1))
