"""Frozen federated item evidence. All predictions use only local training history and model tensors."""
from pathlib import Path
import torch


class ItemOffset:
    def __init__(self,path,device):
        self.state=torch.load(path,map_location=device,weights_only=True)
        s=self.state
        self.pop_logit=((s["count"]+1)*s["m"]/(s["count"].sum()+s["m"])).log()

    @staticmethod
    def lookup(keys,values,index):
        at=torch.searchsorted(keys,index.contiguous()).clamp(max=len(keys)-1)
        return torch.where(keys[at]==index, values[at], 0.)

    @torch.no_grad()
    def __call__(self,users,items):
        s=self.state
        u=users if items.ndim==1 else users[:,None]
        idx=u*s["m"]+items
        obs=self.lookup(s["xkey"],s["xval"],idx)
        p=((s["mass"][items]-obs/s["degree"][u]).clamp(min=0)+1/s["m"])/s["n"]
        evidence=(s["background"][u]+self.lookup(s["qkey"],s["qval"],idx)/p).log()
        smooth=0
        for z,total,ss,kap in s["views"]:
            uv=z[u]
            norm=(uv*uv).sum(-1)
            dot=(uv*total[items]).sum(-1)
            den=s["count"][items]-obs+kap
            smooth+=(dot-obs*norm)/den-.5*(ss[items]-obs*(2*dot-norm))/den.square()
        # Correct log odds against the uniform negative proposal used by the neural loss.
        prior=self.pop_logit[items]
        return prior + evidence + smooth/len(s["views"])

