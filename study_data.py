"""Read fixed splits in sibling worktrees. All metrics use positive-first sampled ranking."""
import pickle
from pathlib import Path
import numpy as np
from item_evidence import train_matrix

SCENES={'BMM':('Book','Movie','Music'), 'FKCB':('Food','Kitchen','Clothing','Beauty'),
        'EAC':('Electronics','Appliances','Computers')}
ROOTS={'BMM':Path('../FedHCDR-Douban/work/data'), 'EAC':Path('../FedHCDR-Retail/work/data'),
       'FKCB':Path('../Federated-Cross-Domain-Recommendation/private/data')}

def path(scene,d):
    return ROOTS[scene]/(d+'_'+scene)

def candidates(scene,d,split):
    p=path(scene,d)
    u,i=np.loadtxt(p/(split+'_data.txt'),dtype=int).T
    if scene=='FKCB':
        with (p/'prep_data'/f'HL_HF_{split}_data.pkl').open('rb') as f:
            data=pickle.load(f)
        assert np.array_equal([r[0] for r in data],i)
        neg=np.stack([r[1] for r in data])
    else:
        neg=np.load(p/(split+'_neg.npy'))
    assert np.array_equal(np.sort(u),np.arange(len(u)))
    return np.column_stack([i,neg])[np.argsort(u)]

def metrics(ranks):
    r=np.asarray(ranks)
    return [float(100*np.mean(x)) for x in (1/r,r<=10,(r<=10)/np.log2(1+r),r<=5,(r<=5)/np.log2(1+r))]

def rank(scores):
    return 1+(scores[:,1:]>scores[:,:1]).sum(1)+.5*(scores[:,1:]==scores[:,:1]).sum(1)
