"""Post-hoc descriptive effects by observable prefix, with the same accounts in paired comparisons."""
import csv
from neighbor_data import *
def show(tag,d):
    p=bank/(d+'4')
    panel=panel_q(d,4)
    l=panel['pos']+1
    n=np.diff(sp.load_npz(p/'real.npz').indptr)
    v=np.load(p/'real.signals.npz')
    coverage=(v['past']>0).sum(1)
    segments={'all':l>0,'no_neighbor':n==0,'has_neighbor':n>0,'no_history_match':(n>0)&(coverage==0),
              'history_match':coverage>0,'short_with_neighbor':(l<=5)&(n>0),'mid_with_neighbor':(l>5)&(l<16)&(n>0),'long_with_neighbor':(l>=16)&(n>0)}
    r=np.load(bank/(d+'_test.npz'))
    def mean(k,suffix=''):
        return np.mean([100./r[k+str(s)+suffix] for s in seeds],0)
    a,b=mean('anchor'),mean('neighbor')
    c=mean('neighbor','_wrong')
    dlt=[a,b,b-a,b-c,b-mean('neighbor','_cut'),b-mean('anchor','_plus'),mean('context')-a,
         100./r['fixed']-100./r['base'],b-100./r['base']]
    for k,m in segments.items():
        if not m.any():continue
        for label,idx in [('sample',0),('full',1)]:
            yield [tag,d,label,k,int(m.sum()),float((v['val'][m,0]>0).mean()),float((v['val'][m,1:]>0).mean()),*[float(q[idx,m].mean()) for q in dlt]]
if __name__=='__main__':
    with (export/'neighbor_groups.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['dataset','domain','protocol','segment','N','positive_support','sampled_negative_support','anchor','neighbor','gain','vs_wrong','vs_cut','vs_score_only','state_vs_anchor','stat_gain','vs_stat_local'])
        for tag,domains in [('douban',dom),('expanded',names)]:
            for d in domains:writer.writerows(show(tag,d))
