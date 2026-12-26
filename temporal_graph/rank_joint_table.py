"""Paired micro results on all covered targets, including target misses of the pool."""
from collections import defaultdict
import json,sys
import numpy as np
from rank_joint import home,read,domains,seeds
from credit_model import write
from sparse_summary import metrics

def packet(t,d,j,left):
    a=read(t,d,j,42)
    r=defaultdict(list)
    for s in seeds:
        p=home/'model'/t/str(s)/f'{d}_{j}_{left}.npz'
        with np.load(p) as f:
            for key in f:r[key].append(f[key])
    prev={42:41,43:42,6:5,7:6,8:7}[j]
    if t=='amazon' and j==6:
        with np.load(home.parent/'boundary'/t/'42'/f'{d}5_meta.npz') as f:
            u=f['uid'][f['target']<a.cut]
    else:u=read(t,d,prev,42).uid
    return a.uid,a.active,np.isin(a.uid,u),{k:np.stack(z) for k,z in r.items()}

def scores(r):
    return np.concatenate([metrics(r),(r<=256)[...,None]*100.],-1)

def compare(t,name,scope,left,inputs,tab,paired,arm='peer',refs=None,emit=True):
    uid,act,back=[np.concatenate(r) for r in zip(*(p[:3] for p in inputs))]
    ranks={k:np.concatenate([v[-1][k] for v in inputs],1) for k in inputs[0][-1]}
    for group,take in [('all',act>=0),('recent',act>0),('returning',back),('inactive',act==0)]:
        if not take.any():continue
        n=take.sum()
        tag=[t,name,scope,left,group,n]
        vals={k:scores(v[:,take]) for k,v in ranks.items()}
        for k,v in (vals.items() if emit else []):
            tab['joint'].append([*tag,k,*np.round(v.mean((0,1)),8)])
        if not paired:continue
        ids,ix=np.unique(uid[take],return_inverse=True)
        count=np.bincount(ix)
        if refs is None:refs=['base','local','wrong','off','swap','constant','long']
        delta=np.stack([vals[arm]-vals[k] for k in refs],2)
        totals=np.zeros((len(ids),len(refs),4));np.add.at(totals,ix,delta.mean(0))
        active=(totals!=0).any((1,2));sizes,mults=np.unique(count[~active],return_counts=True)
        freq=np.r_[np.ones(active.sum()),mults]/len(ids);rows=np.r_[count[active],sizes]
        rng=np.random.default_rng(3981)
        live=totals[active].reshape(active.sum(),4*len(refs))
        out=[]
        for _ in range(10):
            w=rng.multinomial(len(ids),freq,size=200)
            out.append(w[:,:len(live)]@live/(w@rows)[:,None])
        ci=np.percentile(np.vstack(out),[2.5,97.5],axis=0).reshape(2,len(refs),4)
        seed=delta.mean(1)
        for i,k in enumerate(refs):
            for m,title in enumerate(['MRR','HR10','NDCG10','HR256']):
                if left and m!=3:continue
                value=seed[:,i,m]
                tab['joint_pairs'].append([*tag,len(ids),*([arm] if arm!='peer' else []),k,title,*np.round([value.mean(),*ci[:,i,m],*value],8)])

def export():
    tab=defaultdict(list)
    cases=[('amazon','2017',[42,43]),('amazon','2018',[6,7]),('douban','2016',[6,7])]
    reserve='reserve' in sys.argv
    if reserve:cases.append(('douban','extra',[8]))
    for t,name,windows in cases:
        for left in [128,0]:
            panels=[]
            for j in windows:
                batch=[]
                for d in domains[t]:
                    v=packet(t,d,j,left)
                    batch.append(v)
                    compare(t,j,d,left,[v],tab,False)
                compare(t,j,'micro',left,batch,tab,False)
                panels.extend(batch)
            compare(t,name,'micro',left,panels,tab,True)
    for t,ds in domains.items():
        for s in seeds:
            for left in [128,0]:
                fits=json.loads((home/'model'/t/str(s)/f'fit{left}.json').read_text())
                for k,v in fits.items():
                    tab['joint_fit'].append([t,s,left,k,*v['n'],*v['coef'],*['']*(14-len(v['coef']))])
    out=home/('report' if reserve else 'dev')
    out.mkdir(exist_ok=True)
    cols='data period domain fixed group n'
    write(out,'joint',cols+' arm MRR HR10 NDCG10 HR256',tab['joint'])
    write(out,'joint_pairs',cols+' accounts reference metric delta low high seed42 seed2026 seed2027',tab['joint_pairs'])
    write(out,'joint_fit','data seed fixed arm n0 n1 n2 '+' '.join(f'{f}{i}' for i in ['shared',0,1,2] for f in ['score','pop','trend'])+' peer0 peer1',tab['joint_fit'])
    print('Aggregate tables',out,flush=True)
if __name__=='__main__':export()
