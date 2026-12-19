"""Cross-domain ranking trained on masked training edges. No use of validation/test labels in fitting."""
import os,sys,json,pickle
from pathlib import Path
import numpy as np
from types import SimpleNamespace as NS
import torch
from torch.nn import functional as F
os.environ['BMM_ARM']='D'
from kernel import inputs,metric
sys.path.insert(0,str(Path('private/hcdr-v2/src').resolve()))
from models.hl_filter.hl_hf_model import HL_HF
torch.set_num_threads(2)
device='cuda'
def tensor(x):return torch.as_tensor(x,device=device)
def read_train(scene,d):
    path=Path('data')/(d+'_'+scene)
    u,i=np.loadtxt(path/'train_data.txt',dtype=int).T
    m=int((path/'num_items.txt').read_text())
    x=torch.zeros((int(u.max())+1,m),device=device)
    x[tensor(u),tensor(i)]=1.
    if scene=='BMM':neg=np.load(path/'train_neg.npy')
    else:
        with open(path/'prep_data/HL_HF_train_data.pkl','rb') as f:
            rec=pickle.load(f)
        assert np.array_equal(i,[r[0] for r in rec])
        neg=np.stack([r[1] for r in rec])
    return x,u,i,neg
def freeze(scene,d,j,x,root,checkpoint):
    with open(Path('data')/(d+'_'+scene)/'prep_data/HL_HF_graph_data.pkl','rb') as f:
        uu,vv,walk,_=pickle.load(f)
    name,seed=checkpoint.split('-')
    w=root/(name+'-original-'+seed)/'weights'/('domain_'+scene)/('FedHCDR_seed'+seed)/('client%d.pt'%j)
    model=HL_HF(*x.shape,NS(cuda=True,gpu='0',n_rw=128)).to(device)
    model.load_state_dict(torch.load(w,map_location='cpu',weights_only=True)['model'])
    model.eval()
    z=model.graph_convolution_lo(uu.to(device),vv.to(device),walk.to(device))
    if isinstance(z,tuple):z=z[0]
    model.graph_convolution_hi(uu.to(device),vv.to(device))
    def pair(a,b):
        return F.normalize(a,dim=1)@F.normalize(b,dim=1).T
    rating=pair(model.hi_model.U_e,model.hi_model.V_e)
    rating.add_(pair(z,model.lo_model.V_s))
    return F.normalize(z-z.mean(0),dim=1),rating
def kernel(z):
    a=z@z.T
    a.fill_diagonal_(0)
    v,j=a.topk(128)
    return a.zero_().scatter_(1,j,F.normalize(v.relu().square(),p=1,dim=1))
def local_k(x):
    return F.normalize(x/x.sum(0).clamp_min(1).pow(.25),dim=1)
def make_features(x,queries,kernels):
    u,i=queries
    def pick(a):return a[u[:,None],i]
    f=x.sum(0)
    b=x/f.clamp_min(1).sqrt()
    a=b@x.T
    a.fill_diagonal_(0)
    sim=F.normalize(a,dim=1)
    local=pick(a@b)
    freq=f[i]
    # Degree-discounted resource allocation and ordinary item cosine.
    discount=pick((a/x.sum(1).clamp_min(1).sqrt())@x)
    base=[freq.log1p(),(local*10).log1p(),discount.log1p()]
    parts=[]
    for k in kernels:
        align=(F.normalize(k,dim=1)*sim).sum(1)[u,None]
        s=pick(k@x)
        # Empirical Bayes smoothing with one catalogue-average frequency.
        residual=torch.log((s+f.mean()/len(x))/(freq/len(x)+f.mean()/len(x)))
        parts.extend([residual,residual*align*5])
    return torch.stack(base+parts,dim=-1)
def select(x,mode,m):
    a=x[:,:,:3]
    if mode=='local':return a
    z=x[:,:,3:].reshape(*x.shape[:2],2,m,2)
    if mode=='equal':z=z.mean(3,keepdim=True)[...,:1]
    if mode=='domain':z=z[...,:1]
    if mode=='graph':z=z[:,:,:1]
    if mode=='encoder':z=z[:,:,1:]
    return torch.cat([a,z.flatten(2)],-1)
def fit(x):
    # Conditional log-likelihood, one withheld training item against its cached negatives.
    w=torch.zeros(x.shape[-1],device=device,requires_grad=True)
    opt=torch.optim.LBFGS([w],max_iter=40,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss=-F.log_softmax(x@w,1)[:,0].mean()+.001*w.square().sum()
        loss.backward()
        return loss
    with torch.enable_grad():opt.step(closure)
    return w.detach()
@torch.no_grad()
def run(scene,seed,checkpoint,splits):
    root=Path('private/hcdr-v2'+('-fkcb' if scene=='FKCB' else '')).resolve()
    dest=root/('masked-'+checkpoint+'-'+str(seed))
    dest.mkdir(exist_ok=True)
    os.chdir(root/'src')
    dom=['Book','Movie','Music'] if scene=='BMM' else ['Food','Kitchen','Clothing','Beauty']
    messages=[[],[]]
    pairs={}
    # One validation coefficient per scene/backbone; held fixed for every control.
    grid=[0.,1.,2.,4.]
    validation={}
    for j,d in enumerate(dom):
        x,*_=read_train(scene,d)
        messages[0].append(kernel(local_k(x)))
        low,rating=freeze(scene,d,j,x,root,checkpoint)
        messages[1].append(kernel(low))
        for split in splits:
            u,it=inputs(scene,d,split)
            pairs[j,split]=rating[u[:,None],it]
        del rating
    results={s:{} for s in splits}
    weights={}
    for j,d in enumerate(dom):
        x,u,i,neg=read_train(scene,d)
        rng=np.random.default_rng(seed+j*531)
        # Each pass hides one item per account; no masked item participates in that local graph.
        parts=[np.flatnonzero(u==a) for a in range(len(x))]
        draws=[rng.choice(p,min(len(p),4),replace=False) for p in parts]
        folds=[np.array([p[k] for p in draws if k<len(p)]) for k in range(4)]
        q={s:inputs(scene,d,s) for s in splits}
        weights[d]={}
        for permute in [False,True]:
            kernels=[]
            for bank in messages:
                for l,k in enumerate(bank):
                    if l==j:continue
                    if permute:
                        p=tensor(np.random.default_rng(seed+251*l).permutation(len(x)))
                        k=k[p][:,p]
                    kernels.append(k)
            rows=[]
            if splits==['test']:
                saved=json.loads((dest/'fit.json').read_text())[d]
                coefs={k:tensor(v) for k,v in saved.items() if (k=='shuffled')==permute}
            else:
                for ix in folds:
                    users=tensor(u[ix])
                    context=x.clone()
                    context[users,tensor(i[ix])]=0.
                    ids=tensor(np.column_stack([i[ix],neg[ix]]))
                    rows.append(make_features(context,(users,ids),kernels))
                train=torch.cat(rows)
                del rows,context
                modes=['shuffled'] if permute else ['local','equal','domain','personal','graph','encoder']
                coefs={}
                for mode in modes:
                    w=fit(select(train,mode,len(dom)-1).contiguous())
                    coefs[mode]=w
                    weights[d][mode]=w.tolist()
                del train
            for s in splits:
                if s=='test':
                    selection=json.loads((dest/'calibration.json').read_text())
                    strength=selection['strength']
                f=make_features(x,q[s],kernels)
                for mode,w in coefs.items():
                    scores=select(f,mode,len(dom)-1)@w
                    results[s].setdefault(mode,[]).append(metric(scores))
                    if s=='valid':
                        validation.setdefault(mode,[]).append([metric(scores+g*pairs[j,s])[:,0].mean() for g in grid])
                    if s=='test':
                        results[s].setdefault('tuned_'+mode,[]).append(metric(scores+selection['by_mode'][mode]*pairs[j,s]))
                        results[s].setdefault('joint_'+mode,[]).append(metric(scores+strength*pairs[j,s]))
                if not permute:results[s].setdefault('neural',[]).append(metric(pairs[j,s]))
                del f
    if 'test' not in splits:
        (dest/'fit.json').write_text(json.dumps(weights,indent=2))
        curve={k:np.mean(a,axis=0) for k,a in validation.items()}
        v=curve["personal"]
        calibration=dict(grid=grid,valid_mrr=v.tolist(),strength=grid[int(np.argmax(v))],curves={k:y.tolist() for k,y in curve.items()},by_mode={k:grid[int(np.argmax(y))] for k,y in curve.items()})
        (dest/'calibration.json').write_text(json.dumps(calibration,indent=2))
        print(scene,checkpoint,calibration['valid_mrr'],calibration['by_mode'],flush=True)
    for s,data in results.items():
        for mode,z in data.items():
            a=np.stack(z)
            print(scene,seed,checkpoint,s,mode,np.round(a.mean((0,1)),3),np.round(a.mean(1)[:,0],3),flush=True)
            np.save(dest/(s+'-'+mode+'.npy'),a)
if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4:])
