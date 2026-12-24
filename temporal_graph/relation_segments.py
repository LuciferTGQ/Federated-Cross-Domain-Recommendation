"""Descriptive strata fixed by behavior BEFORE the forecast. No coefficient is refit."""
from relation_edges import *
from relation_report import estimate,pub
def groups(tag):
    big=tag=='expanded';ds=data(big)
    recent={};length={}
    for d,(u,h) in ds.items():
        past=rolling_history(d,u,big)
        length[d]=np.diff(past.indptr)
        fresh=(past-h[-1]).maximum(0).tocsr()
        fresh.eliminate_zeros()
        recent[d]=u[np.diff(fresh.indptr)>0]
    scores={};ids=[];masks={}
    seeds=[42,2026,2027]
    for i,(d,(u,h)) in enumerate(ds.items()):
        for view in ['rolling','joint']:
            vals=[]
            for s in seeds:
                f=root/tag/('recent_silent_'+str(s))/(view+'.npz')
                with np.load(f) as q:
                    ids_q=q[d+'/uid'];overlap=q[d+'/overlap']
                    r={k:100/q[d+'/'+k] for k in ['local','real','wrong','stat','time','stat_wrong']}
                    vals.append(r)
            pairs=[('real','local'),('real','wrong')]
            if view=='joint':pairs+=[('stat','time'),('stat','stat_wrong')]
            for a,b in pairs:
                x,y=scores.setdefault(view+'_'+a+'-'+b,([],[]))
                x.append(np.mean([v[a] for v in vals],0))
                y.append(np.mean([v[b] for v in vals],0))
        ids.append(ids_q)
        active=np.isin(ids_q,recent[d]);source=np.isin(ids_q,np.concatenate([v for k,v in recent.items() if k!=d]))
        short=np.isin(ids_q,u[length[d]<=5])
        for k,m in [('target_old_source_fresh',~active&source),('both_old',~active&~source),
                    ('target_fresh_source_old',active&~source),('both_fresh',active&source),
                    ('short_le5',short),('long_gt5',~short)]:
            masks.setdefault(k,[]).append(m&overlap)
    results={}
    for label,mask in masks.items():
        count={d:int(m.sum()) for d,m in zip(ds,mask)}
        rec=dict(count=count)
        # For very small cells give counts only.
        if min(count.values())>=20:
            rec['macro']=estimate(scores,ids,mask)
            rec['domain']={k:{d:(a[:,m]-b[:,m]).mean(1).tolist() for d,a,b,m in zip(ds,x,y,mask)} for k,(x,y) in scores.items()}
        results[label]=rec
        print(tag,label,list(count.values()),np.round([r[1][0] for r in rec.get('macro',{}).values()],4),flush=True)
    (pub/(tag+'_segments.json')).write_text(json.dumps(results,indent=1))
if __name__=='__main__':
    for dataset in sys.argv[1:]:groups(dataset)
