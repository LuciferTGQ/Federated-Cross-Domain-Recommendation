"""Post-hoc check of the simplest local-only path on the short revisit queries.
Reuse the original coefficients. No new local or federated fitting.
"""
from ev_online import *
from ev_fit import read as raw_panel,model
@torch.no_grad()
def apply_early():
    for test,(tag,jobs) in new.items():
        for d,j in frames(tag,jobs):
            for s in seeds:
                fn=path(test,s,d,j,'extra_short')
                if fn.exists():continue
                p=raw_panel(tag,s,d,j,False)
                z=json.loads(cfg(tag,s).read_text())
                assert z['through']<p.cut
                def c(k):return gpu(np.array(z[k]['coef'],'f'))
                p.strong=model(p,c('local_knn'),'local_knn')
                rows={'local':rank(p,p.anchor),'local_knn':rank(p,p.strong)}
                for k in ['raw','adaptive']:
                    rows[k]=rank(p,model(p,c(k),k))
                    rows[k+'_swap']=rank(p,model(p,c(k),k,True))
                with np.load(base/test/str(s)/fn.name) as f:
                    assert np.array_equal(p.uid,f['uid']) and np.array_equal(rows['local_knn'],f['calibrated'])
                    for k in ['uid','plus','twin','local2','online','blend']:rows[k]=f[k]
                fn.parent.mkdir(exist_ok=True,parents=True);np.savez_compressed(fn,**rows)
def save():
    tab=defaultdict(list)
    for key,keys in ({k:[k] for k in new}|{'am_short':['fast17','fast18'],'db_short':['fastd16','fastd17']}).items():
        d=defaultdict(list)
        for name in keys:
            for s in seeds:
                for fn in sorted((home/'extra_short'/name/str(s)).glob('*.npz')):
                    with np.load(fn) as f:
                        for k in f:d[s,k].append(f[k])
        data={k:np.stack([np.concatenate(d[s,k],-1) for s in seeds]) for q,k in d if q==42}
        uid=data.pop('uid')[0]
        m={k:metrics(v) for k,v in data.items()}
        for k,v in m.items():tab['results'].append([key,k,len(uid),*v.mean((0,1))])
        pairs=[('local_knn','local'),('raw','local_knn'),('raw','raw_swap'),('adaptive','local_knn'),
            ('adaptive','adaptive_swap'),('twin','local_knn'),('plus','twin'),('plus','local_knn'),('online','local_knn')]
        compare(key,'all',m,uid,tab,pairs)
        print(key,np.round((m['local_knn']-m['local']).mean((0,1)),4))
    for k,h in [('results','test arm n MRR HR10 NDCG10'),('pairs','test group n accounts arm reference metric delta low high seed42 seed2026 seed2027 min_delete max_delete')]:
        with (home/('extra_short_'+k+'.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(h.split());w.writerows(tab[k])
if __name__=='__main__':apply_early();save()
