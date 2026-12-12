"""Round-boundary checkpoints for full-participation FedHCDR."""
import os
import random
from pathlib import Path
import numpy as np
import torch

def path_for(args):
    return Path(args.checkpoint_dir)/"round-state.pt"

def write_state(r,clients,server,early,decay,args):
    states=[]
    for c in clients:
        t=c.trainer
        states.append((t.model.state_dict(),t.discri.state_dict(),t.hi_optimizer.state_dict(),
                       t.lo_optimizer.state_dict(),t.step))
    payload=dict(round=r,external=server.external,clients=states,global_params=server.global_params,global_reps=server.global_reps,
                 early=vars(early),decay=vars(decay),python=random.getstate(),numpy=np.random.get_state(),
                 torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if args.cuda else None)
    if args.transfer in ("choose","choiceroll"):
        payload["local_uploads"]=[c.U_s[0].detach() for c in clients]
    path=path_for(args)
    tmp=path.with_suffix(".tmp")
    torch.save(payload,tmp)
    os.replace(tmp,path)

def restore(clients,server,early,decay,args):
    # Only load a trusted local training artifact. No external pickle is needed.
    state=torch.load(path_for(args),weights_only=False)
    for c,(model,scorer,hi,lo,step) in zip(clients,state["clients"],strict=True):
        t=c.trainer
        t.model.load_state_dict(model)
        t.discri.load_state_dict(scorer)
        t.hi_optimizer.load_state_dict(hi)
        t.lo_optimizer.load_state_dict(lo)
        t.step=step
    if args.transfer in ("choose","choiceroll"):
        for c,upload in zip(clients,state["local_uploads"],strict=True):
            c.U_s[0]=upload
    server.global_params=state["global_params"]
    server.global_reps=state["global_reps"]
    server.external=state.get("external")
    vars(early).update(state["early"])
    vars(decay).update(state["decay"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if args.cuda:
        torch.cuda.set_rng_state_all(state["cuda"])
    return state["round"]+1

