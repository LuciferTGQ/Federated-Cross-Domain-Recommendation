"""Re-export one rolling snapshot from saved weights. Does not call fit or reset done.json."""
from pathlib import Path
import argparse,os,shutil
os.environ.setdefault('SEQ_CORPUS','douban')
os.environ.setdefault('FLOW_DEVICE','cuda')
import numpy as np
import renew_history as hist

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('year',type=int,choices=(2016,2017,2018))
    p.add_argument('domain',choices=hist.domains)
    p.add_argument('seed',type=int,nargs='?',help='omit for the two non-neural matrices only')
    p.add_argument('--check',action='store_true',help='compare existing matrices, no output matrices written')
    p.add_argument('--logits-only',action='store_true')
    opt=p.parse_args()
    y,d,s=opt.year,opt.domain,opt.seed
    if opt.logits_only and s is None:p.error('--logits-only requires a seed')
    history=hist.root/'history'/str(y)/d
    src=hist.root/'train'/str(s)/str(y)/d
    z=hist.load(y,d)
    plan=[] if opt.logits_only else [history/'knn.npy',history/'forward.npy']
    if s is not None:plan.append(src/'logits.npy')
    need=sum(not f.exists() for f in plan)*(int(z['n'])*int((z['y']>=0).sum())*4+4096)
    if not opt.check and need+8*2**30>shutil.disk_usage(hist.root).free:raise OSError('Not enough free space for this snapshot')
    if not opt.logits_only:hist.build(y,d,dense=not opt.check,check=opt.check)
    if s is not None and (opt.check or not (src/'logits.npy').exists()):
        import renew_train as rt
        torch=rt.torch
        torch.backends.cuda.matmul.allow_tf32=True  # original renew_train (sequence.py)
        torch.manual_seed(s)
        b=rt.build(z,d,src)
        m=rt.make(b,'recent',True)
        state=torch.load(src/'last.pt',map_location='cpu',weights_only=True)
        assert len(state['losses'])==rt.epochs
        m.load_state_dict(state['model'])
        torch.set_rng_state(state['cpu']);torch.cuda.set_rng_state(state['cuda']);del state
        rt.infer(z,d,src,m,b,dense=not opt.check,replay=True,check=opt.check)
    print('checked' if opt.check else 'available',*[str(f) for f in plan])
if __name__=='__main__':main()
