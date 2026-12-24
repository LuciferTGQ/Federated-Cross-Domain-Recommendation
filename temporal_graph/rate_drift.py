"""Post hoc, no refitting. Compare identical accounts and cutoff-relative timing across windows."""
import csv
from rate_transfer import *
def compute(d,tag):
    w=np.load(bank/(tag+'_all_rates.npz'))
    cohorts=[]
    for j in [3,4]:
        q=panel_q(d,j)
        uid=q['uid'][q['ix']] if d in names else q['uid']
        file=(Path('private/amazon-expanded') if d in names else root)/d/('test_days.json' if j==4 else 'valid_days.json')
        t=([16801,17167] if d in names else [16071,16436])[j-3]
        days=json.loads(file.read_text())
        elapsed=np.array([r[-1]-t for r in days])
        gap=np.array([t-r[-2] for r in days])
        length=q['pos']+1
        if j==3:
            profile,items,c,g=block(d,j)
            def score(k):
                a=tensor(w[d+'_'+k])
                rr=[]
                for i in range(0,len(c),256):
                    sl=slice(i,i+256)
                    v=g[sl]+torch.bmm(items[c[sl]],(profile[sl,:len(a)]@a).unsqueeze(-1)).squeeze(-1)
                    rr.append(1+((v>v[:,:1])|((v==v[:,:1])&(c[sl]<c[sl,:1]))).sum(1))
                return 100/torch.cat(rr).cpu().numpy()
            base_score=score('base');cal=score('sequenceLocal')
        else:
            z=np.load(bank/(d+'_rates.npz'))
            base_score=100/z['base'][0];cal=100/z['sequenceLocal'][0]
        cohorts.append((uid,elapsed,gap,length,base_score,cal))
    shared=np.intersect1d(cohorts[0][0],cohorts[1][0])
    for part,(uid,elapsed,gap,length,base_score,cal) in zip(['valid','test'],cohorts):
        for segment,mask in [('all',length>0),('same',np.isin(uid,shared)),('first90',elapsed<90),('later',elapsed>=90),('active',gap<=90),('dormant',gap>90)]:
            if not mask.any():continue
            yield [tag,d,part,segment,int(mask.sum()),float(length[mask].mean()),float(np.median(gap[mask])),float(np.median(elapsed[mask])),float(base_score[mask].mean()),float(cal[mask].mean()),float((cal-base_score)[mask].mean())]
if __name__=='__main__':
    with (export/'rate_drift.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['dataset','domain','period','segment','N','meanLength','medianGapBefore','medianGapAfter','sampleBase','sampleLocal','delta'])
        for tag,domains in [('douban',dom),('expanded',names)]:
            for d in domains:w.writerows(compute(d,tag))
