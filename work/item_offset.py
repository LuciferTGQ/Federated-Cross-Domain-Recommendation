"""Frozen target-specific discriminant learned from federated source user factors."""
import torch


class ItemOffset:
    def __init__(self,path,device):
        self.state=torch.load(path,map_location=device,weights_only=True)
        s=self.state
        self.pop_logit=((s["count"]+1)*s["m"]/(s["count"].sum()+s["m"])).log()

    @classmethod
    def from_state(cls,state):
        obj=cls.__new__(cls)
        obj.state=state
        obj.pop_logit=((state["count"]+1)*state["m"]/(state["count"].sum()+state["m"])).log()
        return obj

    @torch.no_grad()
    def smooth(self,users,items):
        s=self.state
        u=users if items.ndim==1 else users[:,None]
        idx=u*s["m"]+items
        keys=s["xkey"]
        pos=torch.searchsorted(keys,idx.contiguous()).clamp(max=len(keys)-1)
        obs=(keys[pos]==idx).float()
        smooth=0
        for z,total,ss,kap in s["views"]:
            uv=z[u]
            norm=(uv*uv).sum(-1)
            dot=(uv*total[items]).sum(-1)
            den=s["count"][items]-obs+kap
            smooth+=(dot-obs*norm)/den-.5*(ss[items]-obs*(2*dot-norm))/den.square()
        return smooth/len(s["views"])

    def __call__(self,users,items):
        return self.pop_logit[items]+self.smooth(users,items)

