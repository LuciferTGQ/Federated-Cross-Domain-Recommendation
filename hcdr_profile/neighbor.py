"""Does the source help identify more reliable local co-consumers? Training choices same as learn.py."""
from learn import *
from validate import learn,run
def feature(a,u,c,z):
    def pick(m):return m[u[:,None],c]
    f=a.sum(0).clamp_min(1)
    # For observed (u,i), remove item i from paths used to identify its consumers.
    path=(a/f.sqrt())@a.T
    path.fill_diagonal_(0)
    obs=pick(a)
    mass=(pick(path@a)-obs*(f[c]-1)/f[c].sqrt()).clamp_min(0.)
    # Subtract this user's mean similarity among all local paths (item independent).
    sims=torch.stack([torch.nn.functional.normalize(b)@torch.nn.functional.normalize(b).T for b in z]).mean(0)
    sims.fill_diagonal_(0)
    shares=path*sims
    mu=shares.sum(1)/path.sum(1).clamp_min(1e-6)
    votes=pick(shares@a)-obs*pick(sims@a)/f[c].sqrt()
    return (votes-mu[u,None]*mass)/(.1+mass)
@torch.no_grad()
def train2(scene,d,x,views):
    # Reuse the exact same draws as learn.py via a callback.
    feat=[]
    def collect(a,u,c,z):
        feat.append(feature(a,u,c,z))
    train=torch.cat(list(episodes(scene,d,x,views,collect)))
    a,b=coeff[scene][d]['local']
    raw=train[:,:,0].double()*a+train[:,:,1].double()*b
    q=learn[scene][d]['cond']
    base=train@tensor(np.asarray(q[:2]+[0.]*(len(q)-2),np.float32))
    ext=train[:,:,2:]@tensor(np.asarray(q[2:],np.float32))
    stack=torch.stack((base,ext,torch.cat(feat)),2).double()
    order=(raw+torch.rand(raw.shape,device='cuda',dtype=torch.double)*1e-9).topk(20,1).indices
    sel=(order==0).any(1)
    idx=order[sel].sort(1).values
    near=stack[sel].gather(1,idx.unsqueeze(-1).expand(-1,-1,3))
    stage=[(near,.8),(stack,.2)]
    return dict(joint=fit(stage,3,[1.]),only=fit(stage,3,[1.,0.]))
@torch.no_grad()
def cache(scene,d,split,x,views):
    u=torch.arange(x.shape[0],device='cuda')
    c=tensor(np.array(get(panel(scene,d,split),'ids'),dtype=np.int64))
    y=feature(tensor(x.toarray()),u,c,[tensor(whiten(v)) for v in views])
    dest=root/scene/split/d
    dest.mkdir(exist_ok=True,parents=True)
    save(dest/'neighbor',y.cpu().numpy())
def predict(scene,d,split,seed):
    pop,cos,net,e,r,delta=batch(scene,d,split,seed)
    a,b,*w=learn[scene][d]['cond']
    base=a*pop+b*cos+cal[scene][str(seed)]['c']*net
    ext=e@np.asarray(w,np.float32)
    n=get(root/scene/split/d,'neighbor')
    for k,(_,c,f) in params[scene][d].items():yield k,base+c*ext+f*n
if __name__=='__main__':
    torch.manual_seed(413)
    params={}
    for s,ds in scenes.items():
        xs={d:train_matrix(data(s,d)) for d in ds}
        vs={d:source_view(x) for d,x in xs.items()}
        params[s]={}
        for d,x in xs.items():
            v=[vs[g] for g in srcs(s,d)]
            if 'valid' in sys.argv:
                params[s][d]=train2(s,d,x,v)
                print(s,d,params[s][d],flush=True)
            for split in sys.argv[1:]:
                if s=='FKCB' or split!='clean':cache(s,d,split,x,v)
    if 'valid' in sys.argv:
        dump('neighbor.json',params)
        dump('neighbor-validation.json',{s:{k:info(v) for k,v in run(s,'valid',predict).items()} for s in scenes})
