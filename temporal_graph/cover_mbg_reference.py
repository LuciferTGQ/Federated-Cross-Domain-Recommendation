"""CPU replay on ordered official candidates. Only export local held-out logits."""
from cover_mbg_data import *
import torch,sys,os
from types import SimpleNamespace
base=Path.cwd();code=base/'private/mbg-paper/FedDCSR/src'
sys.path.insert(0,str(code))
from models.vgsan.disen_vgsan_model import DisenVGSAN
from local_graph import LocalGraph
torch.set_num_threads(2)
@torch.no_grad()
def replay(i,d):
    path=home/'dcsr'
    path.mkdir(exist_ok=True)
    n=int((data/d/'num_items.txt').read_text())
    args=SimpleNamespace(cuda=False,gpu='0',max_seq_len=16)
    os.chdir(code)
    m=DisenVGSAN(n,args)
    m.load_state_dict(torch.load(f'tested{i}.pt',map_location='cpu',weights_only=True,mmap=True))
    # FixedGraph caches an explicitly coalesced transpose and requires COO input.
    m.eval();m.graph_convolution(LocalGraph(args,d,n).adj.coalesce())
    os.chdir(base)
    for t in ('valid','test'):
        q=np.load(home/d/(t+'.npz'))
        x=torch.tensor(q['x']).long();c=torch.tensor(q['c']).long()
        shift=(x<n).sum(1)[:,None]-16+torch.arange(16)[None,:]
        X=torch.where(shift>=0,x.gather(1,shift.clamp_min(0)),n)
        y=[]
        for a,b in zip(X.split(128),c.split(128)):
            out=m(a)[:,-1,:n]
            y.append(out.gather(1,b).numpy())
        z=np.vstack(y)
        if t=='test':
            saved=np.load(code/(d+'-test.npy')).ravel()
            r=1+(z[:,1:]>z[:,:1]).sum(1)
            print(d,'cpu vs saved',int((r!=saved).sum()),'max rank diff',int(abs(r-saved).max()),'MRR',float(np.mean(100/r)),flush=True)
        np.save(path/f'{d}_{t}.npy',z)
        print(d,t,time.ctime(),flush=True)
if __name__=='__main__':
    for i,d in enumerate(ds):replay(i,d)
