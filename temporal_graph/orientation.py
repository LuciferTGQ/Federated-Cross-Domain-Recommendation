"""Intervene on historical pair direction, keeping the query prefix, neural score and coefficients fixed."""
from readout import *
from collections import defaultdict
coeff=json.loads((out/'order_weights.json').read_text())['rules']
ab=json.loads((out/'ablation.json').read_text())
res=defaultdict(dict)
for d in dom:
    h,_=matrix(d,end)
    g,fwd=operators(d,h,end)
    _,hist,c=queries(d,h,'test')
    z=features(d,'test')
    w=coeff[d]['direction']
    calibrated=project(z,np.array(w))
    for k,A in [('undirected',.5*(fwd+fwd.T)),('backward',fwd.T)]:
        a=calibrated.copy()
        for start in range(0,len(hist),128):
            ix=slice(start,start+128)
            hh=hist[ix]
            x=sp.csr_matrix((np.ones(sum(map(len,hh)),'f'),np.concatenate(hh),np.cumsum([0]+list(map(len,hh)))),shape=(len(hh),h.shape[1]))
            for col,val in [(3,x@A),(5,A[[r[-1] for r in hh]])]:
                a[ix]+=w[col]*(np.log1p(100*gather(val,c[ix])).astype('f2').astype('f')-z[ix,:,col].astype('f'))
        for seed in ab['direction']:
            if seed=='alone':continue
            pred=np.load(base/('stream'+seed)/'test.npz')[d]
            r=rank(pred+ab['direction'][seed]['a']*a)
            res[k+seed][d]=metrics(r).tolist()
for k,v in res.items():print(k,np.mean(list(v.values()),0).round(4))
(out/'orientation.json').write_text(json.dumps(res))
