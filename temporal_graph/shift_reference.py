"""Re-use tested Douban checkpoints on the same queries, rolling priors, local calibration and peer adapter."""
from pair_reference import *
import shift_residual as adapter
from scipy.optimize import minimize
from collections import defaultdict
import time
def fit_coef(t,z):
    def loss(a):
        y=t+float(a[0])*z
        v=(y.logsumexp(1)-y[:,0]).sum(dtype=torch.float64).item()+2*a[0]**2
        p=y.softmax(1);p[:,0]-=1
        return v,np.array([(p*z).sum().item()+4*a[0]])
    opt=minimize(loss,np.zeros(1),jac=True,bounds=[(0.,1.)],method='L-BFGS-B',options={'ftol':1.e-7})
    return float(opt.x[0])
def tensor(a):return torch.as_tensor(a,device=device)
def prior(d,j):
    if j==5:return tensor(np.load(f'private/personal/douban/{d}5/time.npy'))
    p=Path('private/temporal_graph/flow')/f'{d}{j}'
    w=json.loads(Path('temporal_graph/flow/rhythm.json').read_text())[d]['forward']
    return sum(torch.einsum('ijk,k->ij',tensor(np.load(p/(a+'.npy'))).float(),tensor(b)) for a,b in [('readout',w[:5]),('time',w[5:])])
@torch.no_grad()
def logits(seed,i,d):
    os.chdir(base/'private/daily'/(arm+('' if seed==42 else '-'+str(seed)))/'src')
    data=Path('data')/d
    for name in ('train_data.txt','test_data.txt','test_neg.npy','valid_data.txt','valid_neg.npy'):
        assert (data/name).read_bytes()==(base/'private/douban-seq'/d/name).read_bytes()
    n=int((data/'num_items.txt').read_text())
    model=DisenVGSAN(n,args).to(device)
    model.load_state_dict(torch.load(f'tested{i}.pt',map_location=device,weights_only=True))
    model.eval();model.graph_convolution(LocalGraph(args,d,n).adj.to(device))
    train=[list(map(int,v.split()))[1:-1] for v in (data/'train_data.txt').read_text().splitlines()]
    os.chdir(base)
    def scores(rows):
        x=tensor([[n]*(16-len(r))+r for r in rows]).long()
        return torch.cat([model(t)[:,-1,:n] for t in x.split(batch)])
    center=scores([train[k] for k in np.random.default_rng(17).permutation(len(train))[:2048]]).mean(0)
    result={}
    for j in [3,4,5]:
        q=np.load(f'private/personal/douban/{d}{j}/q.npz')
        x=q['x'];c=tensor(q['c']).long()
        pred=scores([v[v<n].tolist() for v in x])
        time_score=prior(d,j)
        if j==3:coeff=fit_coef(time_score.gather(1,c),(pred-center).gather(1,c))
        roll=time_score+coeff*(pred-center)
        r,k=np.where(x<n)
        for s in [roll,pred]:s[tensor(r),tensor(x[r,k]).long()]=-torch.inf
        result[j]=(roll.cpu().numpy(),pred.cpu().numpy())
    return result,coeff
def run():
    assert device=='cuda'
    path=base/'private/stability/douban'
    first=time.time()
    for seed in seeds:
        dest=path/str(seed)/(arm+'_reference.npz')
        if dest.exists():continue
        saved={};details={}
        for i,d in enumerate(['Book','Movie','Music']):
            scores,coef=logits(seed,i,d)
            v=adapter.panel('douban',d,3,seed);v.base=scores[3][0]
            adapter.make_fit(v)
            local,info=adapter.train(v,'local')
            w=adapter.learn(v,'joint',adapter.delta(v,'local',local))
            details[d]=dict(coef=coef,local=info,gate=w.cpu().tolist())
            del v
            for j in [4,5]:
                p=adapter.panel('douban',d,j,seed)
                rows=defaultdict(list)
                a=adapter.model(p,'local',local)[0]
                g=adapter.gate(p,'joint',w)
                for sl in adapter.batches(p.n):
                    s=tensor(scores[j][0][sl]);m=tensor(scores[j][1][sl])
                    b=s+a[sl]@p.item.T
                    l,r=adapter.signals(p,sl)
                    y=b+g[sl,:1]*l+g[sl,1:]*r
                    for k,z in [('native',m),('rolling',s),('local',b),('joint',y)]:
                        rows[k].append(adapter.ranks(z,p,sl))
                for k,v in rows.items():saved[f'{j}/{d}/{k}']=torch.cat(v,1).cpu().numpy()
                del p
        np.savez(dest,**saved)
        dest.with_suffix('.json').write_text(json.dumps(details,indent=1))
        print(arm,seed,'seconds',round(time.time()-first,1),flush=True)
if __name__=='__main__':run()
