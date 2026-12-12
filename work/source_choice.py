"""Compare teacher rows using only binary positives already held by this client."""
import numpy as np
import torch


class SourceChoice:
    def __init__(self, user_items, n):
        self.n=n
        edges=sorted((u,i) for u,items in user_items.items() for i in items)
        users,items=np.array(edges).T
        by_item=np.argsort(items,kind="stable")
        groups=np.split(by_item,np.flatnonzero(np.diff(items[by_item]))+1)
        self.users=users
        degrees=np.bincount(users,minlength=n)
        receivers=[]; pairs=[]; votes=[]
        for g in groups:
            if len(g)<2:
                continue
            row,col=np.where(~np.eye(len(g),dtype=bool))
            u,j=users[g[row]],users[g[col]]
            receivers.append(g[row]); pairs.append(u*n+j); votes.append(1/degrees[j])
        self.receivers=np.concatenate(receivers) if receivers else np.empty(0,dtype=int)
        self.pairs=np.concatenate(pairs) if pairs else np.empty(0,dtype=int)
        self.votes=np.concatenate(votes) if votes else np.empty(0)
        self.perm=np.random.default_rng(931).permutation(n)

    def support(self,weights):
        # Restore non-self softmax probabilities from the centered operator W.
        p=weights.detach().cpu().numpy().ravel()[self.pairs]+1/(self.n-1)
        mass=np.bincount(self.receivers,weights=np.maximum(p,0)*self.votes,minlength=len(self.users))
        return np.bincount(self.users,weights=np.log(np.maximum(mass,1e-12)),minlength=self.n)

    def select(self,own,external,placebo=False):
        choice=self.support(external)>self.support(own)
        if placebo:
            choice=choice[self.perm]
        mask=torch.as_tensor(choice,device=external.device)
        return torch.where(mask[:,None],external,own), float(choice.mean())
