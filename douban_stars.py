"""Threshold sensitivity on old static panels, not a new train/test split."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix,diags
import douban_choice as e
from choice_results import metrics,summary,paired,write
arms=['original','four','matched']
def work(k):
    e.base=Path('private/bmm-stars')/k
    e.base=e.base.resolve()
    e.code=e.base/'src'
    return e.code
def catalog(d):
    raw=e.old/'private'
    uid=np.load(raw/'user_map.npy')
    ids=np.load(raw/(d+'_items.npy'))
    r=np.load(raw/(d+'.npy'),mmap_mode='r')
    r=r[np.isin(r[:,0],uid)&np.isin(r[:,1],ids)]
    stars=np.zeros((len(uid),len(ids)),np.int8)
    np.maximum.at(stars,(np.searchsorted(uid,r[:,0]),np.searchsorted(ids,r[:,1])),r[:,2].astype('i1'))
    return stars
def folder(code,d):return code/'data'/(d+'_BMM')
def prepare():
    for k in arms[1:]:
        work(k)
        if e.code.exists():raise FileExistsError(e.code)
        e.prepare()
    for j,d in enumerate(e.dom):
        f=folder(e.old/'work',d)
        x=np.loadtxt(f/'train_data.txt',dtype=int)
        keep=catalog(d)[tuple(x.T)]>=4
        rng=np.random.default_rng(41242+j)
        # Independent of rating conditional on the count retained for each user.
        order=np.lexsort((rng.random(len(x)),x[:,0]))
        u=x[:,0][order]
        pos=np.arange(len(u))-np.searchsorted(u,u)
        matched=np.zeros_like(keep)
        matched[order]=pos<np.bincount(x[keep,0],minlength=1834)[u]
        assert np.all(np.bincount(x[keep,0])==np.bincount(x[matched,0]))
        for k,m in zip(arms[1:],[keep,matched]):
            dest=folder(work(k),d)
            (dest/'prep_data').rename(dest/'original_cache')
            (dest/'prep_data').mkdir()
            np.savetxt(dest/'train_data.txt',x[m],fmt='%d',delimiter='\t')
            for name in ['train_neg.npy','other.npy']:
                np.save(dest/name,np.load(f/name)[m])
def cosine(f,shape):
    a,b=np.loadtxt(f/'train_data.txt',dtype=int).T
    tr=csr_matrix((np.ones(len(a)),(a,b)),shape=shape)
    norm=diags(1/np.sqrt(np.maximum(1,np.bincount(b,minlength=shape[1]))))
    sim=norm@(tr.T@tr)@norm
    sim.setdiag(0)
    u,t=np.loadtxt(f/'test_data.txt',dtype=int).T
    panels=np.column_stack([t,np.load(f/'test_neg.npy')])
    cumul=np.vstack([np.zeros(3),metrics(np.arange(1,1001)).cumsum(0)])
    batches=[]
    for i in range(0,len(u),128):
        s=slice(i,i+128)
        val=np.take_along_axis((tr[u[s]]@sim).toarray(),panels[s],axis=1)
        lo=(val>val[:,0,None]).sum(1)
        hi=(val>=val[:,0,None]).sum(1)
        batches.append((cumul[hi]-cumul[lo])/(hi-lo)[:,None])
    return np.vstack(batches)
def report(model):
    counts={}
    scores={k:[] for k in arms}
    masks=[]
    runs={}
    for d in e.dom:
        stars=catalog(d)
        ref=folder(e.old/'work',d)
        test=np.loadtxt(ref/'test_data.txt',dtype=int)
        masks.append(stars[tuple(test.T)]>=4)
        counts[d]={'test4':int(masks[-1].sum())}
        for k in arms:
            f=ref if k=='original' else folder(work(k),d)
            x=np.loadtxt(f/'train_data.txt',dtype=int)
            counts[d][k]=dict(n=len(x),cold_targets=int((~np.isin(test[:,1],x[:,1])).sum()))
            if model=='ItemCos':
                z=cosine(f,stars.shape)
            else:
                p=e.oldpath(model) if k=='original' else e.base/(model+'-original-42')
                z=metrics(np.load(p/'log'/(d+'-ranks.npy')).ravel())
                runs[k]=dict(seconds=json.loads((p/'run.json').read_text())['seconds'],**e.stats(p))
            scores[k].append(z)
    result={'counts':counts,'runs':runs,'seed':42,'matched_seed':41242}
    for k,v in scores.items():
        result[k]=dict(all=summary(v,e.dom),target4=summary([x[m] for x,m in zip(v,masks)],e.dom),target3=summary([x[~m] for x,m in zip(v,masks)],e.dom))
        print(model,k,*[np.round(result[k][s]['avg'],3) for s in ['all','target4','target3']])
    for k in ['original','matched']:
        result['four-minus-'+k]=paired((np.array(scores['four'])-scores[k])[None])
    write('stars-'+model+'.json',result)
if __name__=='__main__':
    if 'prepare' in sys.argv:prepare()
    if 'cos' in sys.argv:report('ItemCos')
    if 'train' in sys.argv:
        for k in arms[1:]:
            work(k)
            e.one('FedHCDR','original',42)
        report('FedHCDR')
