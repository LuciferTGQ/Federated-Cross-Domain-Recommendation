"""Descriptive temporal preference diagnostics on fixed, observable subgroups."""
import csv
from neighbor_data import *
def rows(d,tag):
    q=panel_q(d,4);length=q['pos']+1
    if d in names:overlap=np.load(folder(d,4)/'context.npz')['sources']>0
    else:overlap=(np.load(folder(d,4)/'message.npz')['length']>0).any(1)
    group={'all':length>0,'unlinked':~overlap,'linked':overlap,'short_linked':overlap&(length<=5),
           'medium_linked':overlap&(length>5)&(length<16),'long_linked':overlap&(length>=16)}
    with np.load(bank/(d+'_rates.npz')) as r:
        values={k:100./r[k] for k in ['base','itemLocal','activity','bag','sequenceLocal','sequenceFed','sequenceBlend','cross']}
        for k in ['rateLocal','rateFed','rateCross']:
            for s in (['','_wrong','_cut'] if k=='rateCross' else ['']):
                values[k+s]=np.mean([100./r[k+str(seed)+s] for seed in seeds],0)
    for title,m in group.items():
        if m.any():
            for j,protocol in enumerate(('sample','full')):
                out=dict(dataset=tag,domain=d,protocol=protocol,group=title,n=int(m.sum()))
                out.update({k:float(v[j,m].mean()) for k,v in values.items()})
                yield out
if __name__=='__main__':
    with (export/'rate_groups.csv').open('w',newline='') as f:
        w=None
        for tag,domains in [('douban',dom),('expanded',names)]:
            for d in domains:
                for row in rows(d,tag):
                    if w is None:
                        w=csv.DictWriter(f,fieldnames=list(row))
                        w.writeheader()
                    w.writerow(row)
