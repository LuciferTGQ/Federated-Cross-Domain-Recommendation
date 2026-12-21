from calibrate import *
import pickle
from types import SimpleNamespace
sys.path.insert(0,str(original/'src'))
from models.hl_filter.hl_hf_model import HL_HF
from torch.nn.functional import normalize
def panel(s,d,part):return target/str(s)/'panels'/d/part
def load(p,key):return np.load(p/(key+'.npy'),mmap_mode='r')
def profile(p,x,c,vs):
    f=tensor(x.sum(0).A1)
    u=torch.arange(x.shape[0],device='cuda')
    for v in views:
        shrink=[];mean=[]
        for z in vs[v]:
            m=ItemEvidence(x,z)
            dot=(tensor(m.z)@tensor(m.sums).T)[u[:,None],c]
            sq=tensor(m.sq)[c]
            for offset,buf in [(float(m.kappa),shrink),(0.,mean)]:
                den=f[c]+offset
                buf.append(dot/den-.5*sq/den.square())
        for key,y in [('shrink',shrink),('mean',mean)]:
            np.save(p/f'{key}-{v}',torch.stack(y,2).cpu().numpy())
@torch.no_grad()
def neural(s,d,x):
    with open(dataset(s,d)/'prep_data'/'HL_HF_graph_data.pkl','rb') as f:
        uu,vv,walk,_=pickle.load(f)
    path=folder(s)/'D-original-42'/'weights'/'domain_BMM'/'FedHCDR_seed42'/f'client{domains.index(d)}.pt'
    model=HL_HF(*x.shape,SimpleNamespace(cuda=True,gpu='0',n_rw=128)).cuda()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
    model.eval()
    uu,vv=uu.cuda(),vv.cuda()
    model.graph_convolution_lo(uu,vv,walk.cuda())
    model.graph_convolution_hi(uu,vv)
    def cosine(a,b):return normalize(a)@normalize(b).T
    hi=cosine(model.hi_model.U_e,model.hi_model.V_e)
    lo=cosine(model.lo_model.U_s,model.lo_model.V_s)
    return hi,lo
def corr(x,y):return float(np.corrcoef(x.ravel(),y.ravel())[0,1])
@torch.no_grad()
def make(s):
    xs={d:train_matrix(dataset(s,d)) for d in domains}
    vv={v:{d:view(x,v) for d,x in xs.items()} for v in views}
    stats={}
    for d,x in xs.items():
        a=tensor(x.toarray())
        f=a.sum(0).log1p()
        cos=local(a)
        hi,lo=neural(s,d,x)
        vs={v:[vv[v][g] for g in domains if g!=d] for v in views}
        folder_d=dataset(s,d)
        rows=np.loadtxt(folder_d/'train_data.txt',dtype=np.int64)
        j=np.unique(rows[:,0],return_index=True)[1]
        train=tensor(np.column_stack([rows[j,1],np.load(folder_d/'train_neg.npy')[j]]))
        u=torch.arange(len(x.indptr)-1,device='cuda')[:,None]
        stats[d]={}
        for part in ['valid','test']:
            p=panel(s,d,part)
            p.mkdir(parents=True,exist_ok=True)
            r=np.loadtxt(folder_d/(part+'_data.txt'),dtype=np.int64)
            c=tensor(np.column_stack([r[:,1],np.load(folder_d/(part+'_neg.npy'))]))
            assert (a[u,c]==0).all()
            np.save(p/'pop',f[c].cpu().numpy())
            np.save(p/'cos',cos[u,c].cpu().numpy())
            for name,z in [('hi',hi),('lo',lo)]:
                bias=z.mean(0)
                for key,b in [(name,z[u,c]),(name+'bias',bias[c])]:
                    np.save(p/key,b.cpu().numpy())
            profile(p,x,c,vs)
            if part=='valid':
                for name,z in [('hi',hi),('lo',lo),('sum',hi+lo)]:
                    def mrr(ids):
                        y=z[u,ids].cpu().numpy()
                        return float(metric(y)[:,0].mean())
                    bias=z.mean(0)
                    stats[d][name]=dict(train100=mrr(train),valid100=mrr(c[:,:100]),valid1000=mrr(c),
                        popcorr=corr(f.cpu().numpy(),bias.cpu().numpy()),
                        itemshare=float(bias.var()/z.var(dim=1).mean()))
        print(s,d,stats[d]['sum'],flush=True)
    return stats
if __name__=='__main__':
    for s in splits:
        if not (out/f'network-{s}.json').exists():save(f'network-{s}',make(s))
