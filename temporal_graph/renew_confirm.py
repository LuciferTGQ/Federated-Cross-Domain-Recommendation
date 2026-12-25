"""Check each directed source against the user's known target-domain history.
No test-time fit. Use independently corroborated messages for admission, keep ranking inside.
"""
from renew_balance import place
from cover_risk import *
from relation_report import estimate
import csv
dest=Path('private/renew/confirm')
def decision(v,contribution,mean,recent,other,other_mean,other_recent,random_seed=781):
    all_votes=contribution.sum(2)
    def verify(agree,last):
        return (agree>0)&(last>0)
    test=verify(mean,recent)
    shuffled=test.copy()
    # Rate-matched ablation. Keep active sources and approval counts by source.
    gen=np.random.default_rng(random_seed)
    for i in range(test.shape[1]):
        use=v.active[:,i]>0;shuffled[use,i]=gen.permutation(test[use,i])
    def score(delta,allow):
        return np.einsum('nks,ns->nk',delta,allow.astype('d'))
    def split(first,second):
        selected=np.lexsort((v.col,-(v.scores+first)),axis=1)[:,:10]
        a=np.zeros_like(first)
        np.put_along_axis(a,selected,1,1)
        return place(v,second+a*(np.ptp(v.scores+second,axis=1,keepdims=True)+1))
    agree=score(contribution,test)
    wrong=score(other,verify(other_mean,other_recent))
    rec={'local':v.local,'long':place(v,all_votes),'confirm':place(v,agree),
         'admit_confirm':split(agree,all_votes),'admit_random':split(score(contribution,shuffled),all_votes),
         'random':place(v,score(contribution,shuffled)),'swap':place(v,other.sum(2)),
         'confirm_swap':place(v,wrong),'admit_swap':split(wrong,other.sum(2))}
    assert np.array_equal(rec['admit_confirm'][1]<=10,rec['confirm'][1]<=10)
    return rec, test
def diag(tag,d,j):
    name=d+str(j)
    with np.load(source_dir/tag/name/'q.npz') as q:x=q['x']
    info=[]
    for variant in ['real','swap']:
        pairs=[]
        for k in range(2):
            with np.load(source_dir/'rich'/tag/name/f'{k}_{variant}.npz') as z:
                hist=z['seq'];n=len(z['pi']);valid=x<n;L=valid.sum(1)
                w=np.exp2(-.5*np.maximum(0,L[:,None]-1-np.arange(x.shape[1])))*valid
                pairs.append([hist.sum(1)/L,(hist*w).sum(1)/w.sum(1)])
        info.append(np.stack(pairs,axis=2))
    carry={}
    for s in seeds:
        v=panel(tag,d,s,j);q=panel(tag,d,s,j,True)
        pars=json.loads((pool/tag/f'{d}{s}_risks.json').read_text())['long']
        def part(x):return x.orig*apply(x,pars)[1][:,None,:]
        obs,confirmed=decision(v,part(v),*info[0],part(q),*info[1])
        assert np.array_equal(obs['long'],np.load(pool/tag/f'{d}{s}_risks.npz')[str(j)+'/long'])
        for k,r in obs.items():carry.setdefault(k,[]).append(r)
    np.savez(dest/(tag+'_'+name+'.npz'),uid=v.uid,confirmed=confirmed,active=v.active,**carry)
    return v.uid,{k:metrics(np.stack(x)).mean(0) for k,x in carry.items()}
source_dir=Path('private/personal')
def main():
    dest.mkdir(parents=True,exist_ok=True)
    out=[];ci=[]
    for tag in ['expanded','douban']:
        for j in [4,5]:
            ds=domains(tag)
            ids,rows=zip(*(diag(tag,d,j) for d in ds))
            arms={k:[r[k] for r in rows] for k in rows[0]}
            for k,X in arms.items():
                a=[x.mean(1) for x in X];macro=np.mean(a,0)
                for d,z in zip(ds+['macro','micro'],a+[macro,np.concatenate(X,1).mean(1)]):
                    out.append([tag,j,d,k,*np.round(z[1],7)])
                print(tag,j,k,*macro[1].round(5),flush=True)
            for i,key in enumerate(('MRR','HR','NDCG')):
                pairs={(k,b):([x[:,:,i] for x in arms[k]],[x[:,:,i] for x in arms[b]]) for k in ['confirm','admit_confirm']
                     for b in ['local','long',('random' if k=='confirm' else 'admit_random'),('confirm_swap' if k=='confirm' else 'admit_swap')]}
                for (a,b),r in estimate(pairs,ids,[np.ones(len(u),bool) for u in ids]).items():ci.append([tag,j,key,a,b,*np.round(r[1],7)])
    for name,h,rows in [('scores','data period domain model MRR HR NDCG',out),('paired','data period metric arm control diff lo hi',ci)]:
        with (dest/(name+'.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(h.split());w.writerows(rows)
if __name__=='__main__':main()
