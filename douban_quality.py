"""Static task audit on the same 1834 accounts, with first positive date for each item."""
from pathlib import Path
import json,hashlib,numpy as np
from scipy.sparse import csr_matrix,diags
import douban_choice as e
from choice_results import metrics,paired
r=e.old/'private'
users=np.load(r/'user_map.npy')
report={}
deltas=[]
for d in e.dom:
    ids=np.load(r/(d+'_items.npy'))
    x=np.load(r/(d+'.npy'),mmap_mode='r')
    x=x[np.isin(x[:,0],users)]
    pos=x[x[:,2]>=3]
    allpos=len(np.unique(pos[:,:2],axis=0))
    obs=x[np.isin(x[:,1],ids)]
    known=np.zeros((len(users),len(ids)),bool)
    known[np.searchsorted(users,obs[:,0]),np.searchsorted(ids,obs[:,1])]=True
    first=np.full(known.shape,2**62,dtype=np.int64)
    pos=obs[obs[:,2]>=3]
    np.minimum.at(first,(np.searchsorted(users,pos[:,0]),np.searchsorted(ids,pos[:,1])),pos[:,3])
    info=report[d]=dict(raw_positive_pairs=allpos,in_catalog=int((first<2**62).sum()))
    scores=[]
    for key,root in [('original',e.old/'work'),('restored',Path('private/bmm-history/src'))]:
        f=root/'data'/(d+'_BMM')
        edges={s:np.loadtxt(f/(s+'_data.txt'),dtype=int) for s in ('train','valid','test')}
        union=np.vstack(list(edges.values()))
        assert len(np.unique(union,axis=0))==len(union) and (first[tuple(union.T)]<2**62).all()
        if key=='restored':assert len(union)==info['in_catalog']
        for s,arr in edges.items():
            neg=np.load(f/(s+'_neg.npy'),mmap_mode='r')
            assert len(neg)==len(arr)
            for lo in range(0,len(neg),2048):
                z=neg[lo:lo+2048]
                assert not known[arr[lo:lo+len(z),0,None],z].any()
                assert np.all(np.diff(np.sort(z,axis=1),axis=1)>0)
        u,t=edges['test'].T
        v=edges['valid'][:,1]
        assert np.array_equal(u,np.arange(len(users))) and np.array_equal(u,edges['valid'][:,0])
        if key=='original':old=edges
        else:
            assert np.array_equal(old['valid'],edges['valid']) and np.array_equal(old['test'],edges['test'])
            assert np.array_equal(old['train'],edges['train'][:len(old['train'])])
        a,b=edges['train'].T
        future=first[a,b]>first[a,t[a]]
        counts=np.bincount(a)
        support=np.bincount(b)
        train=csr_matrix((np.ones(len(a)),(a,b)),shape=known.shape)
        norm=diags(1/np.sqrt(support))
        sim=norm@(train.T@train)@norm
        sim.setdiag(0)
        c=np.column_stack([t,np.load(f/'test_neg.npy')])
        lo=[];hi=[]
        for i in range(0,len(u),128):
            val=np.take_along_axis((train[i:i+128]@sim).toarray(),c[i:i+128],axis=1)
            lo.extend((val>val[:,0,None]).sum(1))
            hi.extend((val>=val[:,0,None]).sum(1))
        cumul=np.vstack([np.zeros(3),metrics(np.arange(1,1001)).cumsum(0)])
        score=(cumul[hi]-cumul[lo])/(np.array(hi)-lo)[:,None]
        scores.append(score)
        info[key]=dict(train=len(a),train_per_user=np.percentile(counts,[0,25,50,75,95,100]).tolist(),share_targets_any_later_train=len(np.unique(a[future]))/len(u),share_later_train_edges=float(future.mean()),positive_coverage=len(union)/allpos,itemcos=score.mean(0).tolist())
        print(d,key,len(a),np.round([info[key][z] for z in ['share_targets_any_later_train','share_later_train_edges','positive_coverage']],3),np.round(score.mean(0),3),flush=True)
    deltas.append(scores[1]-scores[0])
report['cosine_delta']=paired(np.stack(deltas)[None])
Path('selection/quality.json').write_text(json.dumps(report,indent=2))
