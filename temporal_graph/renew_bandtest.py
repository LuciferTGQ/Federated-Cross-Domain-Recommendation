"""Verify that preserving the local recency mix beats equally sized random partitions."""
from renew_transfer import *
from relation_report import estimate
import csv
def study(year,d):
    home=dest/str(year)/d
    v=context(year,d,'real');w=context(year,d,'swap')
    cfg=json.loads((dest/(d+'_gate.json')).read_text())['gate']
    noise=np.random.default_rng(7727).random(len(v.share))
    era=group(v.share[v.col],noise[v.col])
    real=apply(v,cfg)[0];wrong=apply(w,cfg)[0]
    z=np.load(home/'transfer.npz')
    prior=metrics(z['local'])
    obs=metrics(z['preserve'])
    mismatch=metrics(place(v,wrong,era)[1])
    assert np.array_equal(place(v,real,era)[1],z['preserve'])
    # Outside local top 128 the rank is invariant. Do not use labels when allocating groups.
    use=np.flatnonzero((v.label>=0)&v.active.any(1))
    short=SimpleNamespace(scores=v.scores[use],col=v.col[use],local=v.local[:,use],sample=None,label=v.label[use])
    rng=np.random.default_rng(23371)
    delta=[];m=np.zeros_like(prior[use])
    for t in range(99):
        g=group(rng.random(len(v.share))[short.col],short.col)
        s=metrics(place(short,real[use],g)[1])-prior[use]
        m+=s
        delta.append(s.sum(0)/len(prior))
    avg=prior.copy();avg[use]+=m/len(delta)
    h=load(year,d)
    return h['uid'][h['row'][h['y']>=0]],dict(local=prior,preserve=obs,mismatch=mismatch,random=avg,long=metrics(z['long'])),np.stack(delta)
def main():
    rows=[]
    for y in [2017,2018]:
        ids,tests,deltas=zip(*(study(y,d) for d in domains))
        for j,metric in enumerate(['MRR','HR10','NDCG10']):
            def pack(k):return [np.stack([s[k][:,j]]*2) for s in tests]
            ci=estimate({k:(pack('preserve'),pack(k)) for k in ['local','long','random','mismatch']},ids,[np.ones(len(i),bool) for i in ids])
            delta=ci['local'][0][0];roll=np.mean(deltas,0)[:,j]
            rows.append([y,metric,*np.round(np.concatenate([v[0] for v in ci.values()]),7),int(sum(roll>=delta)),len(roll)])
            print(y,metric,np.round(ci['local'][0],5),np.round(ci['random'][0],5),np.round(ci['mismatch'][0],5),int(sum(roll>=delta)),flush=True)
    with (root/'summary/bandtest.csv').open('w',newline='') as f:
        z=csv.writer(f);z.writerow(['year','metric']+[a+'_'+b for a in ['local','long','random','mismatch'] for b in ['delta','lo','hi']]+['random_at_least_real','draws']);z.writerows(rows)
if __name__=='__main__':main()
