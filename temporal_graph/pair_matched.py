"""Give the previous sequence references the same fixed directional evidence and validation grid."""
import os,sys,json,subprocess
from pathlib import Path
base=Path.cwd()
folder=base/'private/temporal_graph/pairing'
if len(sys.argv)==1:
    from pair_fixed import fixed
    import numpy as np
    for d in ('Book','Movie','Music'):
        np.save(folder/(d+'_direction.npy'),fixed(d))
    for arm in ('FedDCSR','LocalDCSR','FairFRL'):
        subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),arm],check=True)
    sys.exit()
from pair_reference import *
from sparse_summary import seeds
domains=['Book','Movie','Music']
grid=[0.,.25,.5,1.,2.,4.]
def inputs(d,n,part):
    data=Path('data')/d
    for name in (part+'_data.txt',part+'_neg.npy'):
        assert (data/name).read_bytes()==(base/'private/douban-seq'/d/name).read_bytes()
    rows=[list(map(int,s.split()))[1:] for s in (data/(part+'_data.txt')).read_text().splitlines()]
    x=torch.tensor([[n]*(args.max_seq_len+1-len(r))+r[:-1] for r in rows],device=device)
    c=torch.as_tensor(np.column_stack(([r[-1] for r in rows],np.load(data/(part+'_neg.npy')))),device=device,dtype=torch.long)
    return x,c
@torch.no_grad()
def trial(seed):
    os.chdir(base/'private/daily'/(arm+('' if seed==42 else '-'+str(seed)))/'src')
    vals=[];obs={};prediction=[]
    for i,d in enumerate(domains):
        n=int(Path('data',d,'num_items.txt').read_text())
        model=DisenVGSAN(n,args).to(device)
        model.load_state_dict(torch.load(f'tested{i}.pt',map_location=device,weights_only=True))
        model.eval()
        model.graph_convolution(LocalGraph(args,d,n).adj.to(device))
        def predict(x):
            return torch.cat([model(t)[:,-1,:n] for t in x.split(batch)])
        x,c=inputs(d,n,'valid')
        s=predict(x).gather(1,c)
        g=torch.as_tensor(np.load(base/'private/temporal_graph/transfer'/(d+'_valid_direction.npy')),device=device)
        curve=[]
        for a in grid:
            z=s+a*g
            curve.append(float((100./(1+(z>z[:,:1]).sum(1))).mean()))
        vals.append(curve)
        x,c=inputs(d,n,'test')
        prediction.append((x,c,predict(x)))
        del model
    curve=np.array(vals).mean(0)
    alpha=grid[curve.argmax()]
    for d,(x,c,s) in zip(domains,prediction):
        n=s.size(1)
        bias=torch.as_tensor(np.load(folder/(d+'_direction.npy')),device=device)
        ii,jj=torch.where(x<n)
        items=torch.arange(n,device=device)
        for k,a in [('direction',alpha),('common',2.),('prior',None)]:
            z=bias.clone() if a is None else s+a*bias
            z[ii,x[ii,jj]]=-torch.inf
            v=z.gather(1,c)
            a1=1+((v>v[:,:1])|((v==v[:,:1])&(c<c[:,:1]))).sum(1)
            a2=1+((z>v[:,:1])|((z==v[:,:1])&(items<c[:,:1]))).sum(1)
            obs[d+'_'+k]=torch.stack([a1,a2]).cpu().numpy()
    np.savez(dest/(arm+str(seed)+'_dir.npz'),**obs)
    print(arm,seed,alpha,np.round(np.mean([metrics(obs[k]).mean(1) for k in obs if k.endswith('direction')],0).flatten(),4))
    return dict(grid=grid,coef=alpha,curve=curve.tolist())
results={seed:trial(seed) for seed in seeds}
(base/'temporal_graph/pairing'/(arm+'_direction.json')).write_text(json.dumps(results,indent=1))
