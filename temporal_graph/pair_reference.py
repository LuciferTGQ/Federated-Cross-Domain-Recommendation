"""Re-score the actual daily checkpoints, never refit. Separate processes for different implementations."""
import os,sys,json,subprocess
from pathlib import Path
from types import SimpleNamespace
base=Path.cwd()
if __name__=='__main__' and len(sys.argv)==1:
    for arm in ('FedDCSR','LocalDCSR','FairFRL'):
        subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),arm],check=True)
    sys.exit()
import torch
import numpy as np
torch.set_num_threads(2)
from sparse_summary import metrics,seeds
dest=base/'private/temporal_graph/pairing'
arm=sys.argv[1]
sys.path.insert(0,str(base/'private/daily'/arm/'src'))
from local_graph import LocalGraph
from models.vgsan.disen_vgsan_model import DisenVGSAN
gpu=os.environ.get('REFERENCE_CUDA')=='1'
args=SimpleNamespace(cuda=gpu,gpu='0',max_seq_len=16)
device='cuda' if gpu else 'cpu'
if gpu:
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
dest=dest/('replay_'+device)
dest.mkdir(exist_ok=True)
batch=256 if gpu else 128
@torch.no_grad()
def evaluate(i,d):
    data=Path('data')/d
    for name in ('train_data.txt','test_data.txt','test_neg.npy'):
        assert (data/name).read_bytes()==(base/'private/douban-seq'/d/name).read_bytes()
    n=int((data/'num_items.txt').read_text())
    model=DisenVGSAN(n,args).to(device)
    model.load_state_dict(torch.load(f'tested{i}.pt',map_location=device,weights_only=True))
    model.eval()
    model.graph_convolution(LocalGraph(args,d,n).adj.to(device))
    rows=[list(map(int,s.split()))[1:] for s in (data/'test_data.txt').read_text().splitlines()]
    x=torch.tensor([[n]*(args.max_seq_len+1-len(r))+r[:-1] for r in rows],device=device)
    y=torch.tensor([r[-1] for r in rows],device=device)[:,None]
    neg=torch.as_tensor(np.load(data/'test_neg.npy'),dtype=torch.long,device=device)
    ranks=[];idx=torch.arange(n,device=device)
    for j in range(0,len(x),batch):
        sl=slice(j,j+batch)
        z=model(x[sl])[:,-1,:n].contiguous()
        ref=z.gather(1,y[sl]);v=z.gather(1,neg[sl])
        saved=1+(v>ref).sum(1)
        sample=1+((v>ref)|((v==ref)&(neg[sl]<y[sl]))).sum(1)
        a,b=torch.where(x[sl]<n)
        z[a,x[sl][a,b]]=-torch.inf
        full=1+((z>ref)|((z==ref)&(idx<y[sl]))).sum(1)
        ranks.append(torch.stack([sample,full,saved]))
    r=torch.cat(ranks,dim=1).cpu().numpy()
    historical=np.load(f'{d}-test.npy').ravel()
    diff=r[2]-historical
    return r[:2],dict(queries=len(rows),changed=int(np.count_nonzero(diff)),maxRankDiff=int(np.max(abs(diff))),tiebreak=int(np.count_nonzero(r[0]-r[2])))
if __name__=='__main__':
    meta={}
    for seed in seeds:
        os.chdir(base/'private/daily'/(arm+('' if seed==42 else '-'+str(seed)))/'src')
        data={};meta[seed]={}
        for i,d in enumerate(['Book','Movie','Music']):
            data[d],meta[seed][d]=evaluate(i,d)
        np.savez(dest/(arm+str(seed)+'.npz'),**data)
        print(arm,seed,np.mean([metrics(r).mean(1) for r in data.values()],0).round(4).flatten(),meta[seed],flush=True)
    (dest/(arm+'_replay.json')).write_text(json.dumps(dict(device=device,check=meta),indent=1))
