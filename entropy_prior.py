"""Fit temperature so a user's catalogue prior has the entropy of smoothed local item counts."""
import numpy as np
import torch


@torch.no_grad()
def catalogue_scale(ue,ve,us,vs,linear,counts,archived):
    mass=(counts.astype(float)+1)/(counts.sum()+len(counts))
    entropy=float(-(mass*np.log(mass)).sum())
    temps=[];zs=[]
    # Candidate-independent temperatures and softmax partition functions.
    for a in range(0,len(ue),32):
        raw=linear[None,:].expand(min(32,len(ue)-a),-1)
        if not archived:
            raw=raw+(ue[a:a+32]@ve.T+us[a:a+32]@vs.T)/128**.5
        mx=raw.max(1,keepdim=True).values
        s=raw-mx
        lo=torch.zeros_like(mx); hi=torch.ones_like(mx)
        def evaluate(t):
            z=s*t
            p=z.exp()
            mass=p.sum(1,keepdim=True)
            return mass.log()-(z*p).sum(1,keepdim=True)/mass,mass.log()+mx*t
        for _ in range(12):
            larger=evaluate(hi)[0]>entropy
            if not larger.any():break
            hi=torch.where(larger,hi*2,hi)
        for _ in range(16):
            mid=(hi+lo)/2
            larger=evaluate(mid)[0]>entropy
            lo=torch.where(larger,mid,lo);hi=torch.where(larger,hi,mid)
        scale=(lo+hi)/2
        temps.append(scale.flatten().numpy());zs.append(evaluate(scale)[1].flatten().numpy())
    return np.concatenate(temps),np.concatenate(zs),mass

