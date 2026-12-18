"""Round state for the two MBG models. Only load our own local training file."""
from pathlib import Path
import torch,random,numpy as np,os,logging
def save(r,clients,server,early,decay):
    records=[]
    for c in clients:
        t=c.trainer
        records.append((t.model.state_dict(),t.discri.state_dict() if hasattr(t,'discri') and t.discri is not None else None,t.optimizer.state_dict(),t.step))
    path=Path('last.pt')
    torch.save(dict(round=r,records=records,params=server.global_params,reps=getattr(server,'global_reps',None),early=vars(early),decay=vars(decay),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),np=np.random.get_state(),py=random.getstate()),'state.tmp')
    os.replace('state.tmp',path)
def restore(clients,server,early,decay):
    if not Path('last.pt').exists():return 1
    z=torch.load('last.pt',weights_only=False,map_location='cpu',mmap=True)
    for c,(m,d,o,step) in zip(clients,z['records'],strict=True):
        t=c.trainer
        t.model.load_state_dict(m)
        if d is not None:t.discri.load_state_dict(d)
        t.optimizer.load_state_dict(o)
        t.step=step
    server.global_params=[{k:v.cuda() for k,v in p.items()} for p in z['params']]
    if z['reps'] is not None:server.global_reps=z['reps'].cuda()
    vars(early).update(z['early'])
    vars(decay).update(z['decay'])
    torch.set_rng_state(z['cpu'])
    torch.cuda.set_rng_state_all(z['cuda'])
    np.random.set_state(z['np'])
    random.setstate(z['py'])
    logging.info('Resuming from round %d',z['round']+1)
    return z['round']+1
