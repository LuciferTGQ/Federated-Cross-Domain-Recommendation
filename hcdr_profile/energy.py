"""Sensitivity of validation results to the magnitude versus the direction of source messages."""
from components import *
from validate import learn
@torch.no_grad()
def analyze(s):
    ds=scenes[s]
    xs={d:train_matrix(data(s,d)) for d in ds}
    vs={d:source_view(x) for d,x in xs.items()}
    energy={}
    for d,v in vs.items():
        norm=np.linalg.norm(whiten(v),axis=1)
        tot=np.sort(norm**2)
        energy[d]=rnd([np.median(norm),np.sqrt((norm**2).mean()),tot.max()**.5,tot[-int(len(norm)*.01):].sum()/tot.sum()])
    print(s,'norm',energy,flush=True)
    result={}
    for d,x in xs.items():
        ids=t(np.array(get(panel(s,d,'valid'),'ids'),dtype=np.int64))
        u=torch.arange(x.shape[0],device='cuda')
        a=t(x.toarray())
        own=a[u[:,None],ids]
        b,c,*ws=learn[s][d]['cond']
        q={}
        for src,w in zip(srcs(s,d),ws):
            m=ItemEvidence(x,vs[src])
            z=t(m.z)
            den=t(m.count)[ids]-own+float(m.kappa)
            def score(v):
                sums=a.T@v
                dot=(v@sums.T)[u[:,None],ids]
                norm=v.square().sum(1,keepdim=True)
                pen=.5*(sums.square().sum(1)[ids]-own*(2*dot-norm))/den.square()
                return (dot-own*norm)/den-pen
            unit=torch.nn.functional.normalize(z)
            length=z.norm(dim=1,keepdim=True)
            def add(k,v):q[k]=q.get(k,0)+float(w)*score(v)
            add('normalized',unit*length.square().mean().sqrt())
            add('real',z)
            for seed in seeds:
                p=t(rotate(xs[src],seed))
                add(f'swap_dir_{seed}',unit[p]*length)
                add(f'swap_len_{seed}',unit*length[p])
        rows=[]
        for seed in seeds:
            pop,cos,net,*_=batch(s,d,'valid',seed)
            base=b*pop+c*cos+cal[s][str(seed)]['c']*net
            vals=[base]+[base+q[k].cpu().numpy() for k in ['real','normalized',f'swap_dir_{seed}',f'swap_len_{seed}']]
            rows.append([metric(v).mean(0) for v in vals])
        result[d]=rnd(np.mean(rows,axis=0))
        print(d,np.array(result[d])[:,0].round(3),flush=True)
    return dict(norm=energy,validation=result,mean=rnd(np.mean(list(result.values()),0)))
if __name__=='__main__':
    dump('energy.json',{s:analyze(s) for s in scenes})
