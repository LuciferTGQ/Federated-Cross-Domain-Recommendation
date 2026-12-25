"""Same Amazon queries across clients, original and matched rolling/transfer scores."""
from shift_residual import *
from collections import defaultdict
import os
from types import SimpleNamespace
import hashlib
home=Path('private/coverage')
ds=['CDs_and_Vinyl','Books','Movies_and_TV']
tag='expanded'
seed=42
def coeff(t,z):
    def loss(a):
        y=t+float(a[0])*z
        v=(y.logsumexp(1)-y[:,0]).sum(dtype=torch.float64).item()+2*a[0]**2
        p=y.softmax(1);p[:,0]-=1
        return v,np.array([(p*z).sum().item()+4*a[0]])
    return float(minimize(loss,[0.],jac=True,bounds=[(0.,1.)],method='L-BFGS-B',options={'ftol':1.e-7}).x[0])
def prior(d,j):
    if j==5:return np.load(source/tag/(d+'5')/'time.npy',mmap_mode='r')
    return np.load(source.parent/'relations'/tag/(d+'3')/('valid_full.npy' if j==3 else 'rolling.npy'),mmap_mode='r')[:,0]
def align(d,j,n):
    q=np.load(source/tag/f'{d}{j}'/'q.npz')
    x=gpu(q['x']).long();l=(x<n).sum(1)
    ix=l[:,None]-32+torch.arange(32,device='cuda')
    return torch.where(ix<0,n,x.gather(1,ix.clamp_min(0)))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def reference(name):
    path=home/name/str(seed);code=(path/'src').resolve()
    sys.path.insert(0,str(code))
    from local_graph import LocalGraph
    from models.vgsan.disen_vgsan_model import DisenVGSAN
    torch.backends.cuda.matmul.allow_tf32=True
    args=SimpleNamespace(cuda=True,gpu='0',max_seq_len=32)
    start=time.time()
    for i,d in enumerate(ds):
        dest=path/(d+'_replay.npz')
        if dest.exists():continue
        data=code/'data'/d
        for a in ['train_data.txt','valid_data.txt','test_data.txt','valid_neg.npy','test_neg.npy']:
            assert digest(data/a)==digest(Path('private/amazon-expanded')/d/a)
        n=int((data/'num_items.txt').read_text())
        m=DisenVGSAN(n,args).cuda()
        m.load_state_dict(torch.load(code/f'tested{i}.pt',map_location='cpu',weights_only=True))
        m.eval().requires_grad_(False)
        cwd=Path.cwd()
        try:
            os.chdir(code)
            m.graph_convolution(LocalGraph(args,d,n).adj.cuda())
        finally:os.chdir(cwd)
        tr=[list(map(int,r.split()))[1:-1] for r in (data/'train_data.txt').read_text().splitlines()]
        ix=np.random.default_rng(17).permutation(len(tr))[:2048]
        inp=gpu([[n]*(32-len(tr[k]))+tr[k] for k in ix]).long()
        def pred(x):return m(x)[:,-1,:n].contiguous()
        center=sum(pred(x).sum(0) for x in inp.split(256))/len(inp)
        rec={};details={}
        for j in (3,4,5):
            p=panel(tag,d,j,seed)
            x=align(d,j,n);z=prior(d,j)
            if j==3:
                nn=[];tt=[]
                for sl in batches(p.n):
                    nn.append((pred(x[sl])-center).gather(1,p.c[sl]))
                    tt.append(gpu(np.array(z[sl])).gather(1,p.c[sl]))
                a=coeff(torch.cat(tt),torch.cat(nn))
                del nn,tt
                class Memory:
                    def __getitem__(self,sl):
                        y=gpu(np.array(z[sl]))+a*(pred(x[sl])-center)
                        row,pos=torch.where(x[sl]<n)
                        y[row,x[sl][row,pos]]=-torch.inf
                        return y.cpu().numpy()
                p.base=Memory()
                make_fit(p)
                local,info=train(p,'local')
                w=learn(p,'joint',delta(p,'local',local))
                details.update(weight=a,local=info,gate=w.cpu().tolist())
            else:
                rows=defaultdict(list)
                slopes=model(p,'local',local)[0];g=gate(p,'joint',w)
                raw=[]
                for sl in batches(p.n):
                    logits=pred(x[sl])
                    if j==4:
                        v=logits.gather(1,p.c[sl]);raw.append((1+(v>v[:,:1]).sum(1)).cpu().numpy())
                    y=gpu(np.array(z[sl]))+a*(logits-center)
                    r,c=torch.where(x[sl]<n)
                    for h in [y,logits]:h[r,x[sl][r,c]]=-torch.inf
                    b=y+slopes[sl]@p.item.T
                    l,u=signals(p,sl)
                    t=b+g[sl,:1]*l+g[sl,1:]*u
                    for k,v in [('native',logits),('rolling',y),('local',b),('joint',t)]:
                        rows[k].append(ranks(v,p,sl))
                if j==4:
                    old=np.load(code/(d+'-test.npy')).ravel()
                    diff=abs(np.concatenate(raw)-old)
                    details.update(changed=int((diff>0).sum()),max_abs_rank=int(diff.max()),orig=metrics(old).mean(0).tolist())
                    print(name,d,'sampled rank audit',details['changed'],details['max_abs_rank'],flush=True)
                for k,v in rows.items():rec[f'{j}/{k}']=torch.cat(v,1).cpu().numpy()
                rec[f'{j}/id']=p.uid
                print(name,d,j,round(time.time()-start,1),[round(metrics(rec[f'{j}/{k}'][1]).mean(0)[0],5) for k in rows],flush=True)
            del p
        np.savez(dest,**rec)
        dest.with_suffix('.json').write_text(json.dumps(details,indent=1))
@torch.no_grad()
def hcdr():
    from pt_checkyear import ready,load,predict_batches,current_data
    from pair_eval import ranks as get_rank
    bs,_=ready(True);_,ms,_=load(bs,True,'recent_silent',seed)
    dest=home/'SeqHCDR'/str(seed);dest.mkdir(exist_ok=True,parents=True)
    for b,m in zip(bs,ms):
        d=b.domain;rec={};old=np.load(root/tag/str(seed)/(d+'_residual.npz'))
        for j,t in [(4,'test'),(5,'later')]:
            if j==5:current_data(b)
            x,_,c=b.s[t]
            rec[f'{j}/native']=np.concatenate([get_rank(y,x[sl],c[sl]) for sl,y in predict_batches(m,b,t)],1)
            for k in ['local','joint','id','base']:rec[f'{j}/'+('rolling' if k=='base' else k)]=old[f'{j}/{k}']
        np.savez(dest/(d+'_replay.npz'),**rec)
        print('SeqHCDR',d,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='SeqHCDR':hcdr()
    else:reference(sys.argv[1])
