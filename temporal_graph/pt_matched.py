"""Did the same matched accounts keep benefitting over time? Descriptive only."""
from pt_report import *
def analyse(tag):
    ds=list(json.loads((dst/(tag+'_later.json')).read_text()))
    results={}
    for model,f1,f2,x,y in [
        ('annual','joint','annual5','real','local'),
        ('personal','results','late','joint','control'),
        ('federated','fed4','fed5','both','fed'),
        ('history','risk4','risk5','rich_personal','base'),
        ('anchor','anch4','anch5','joint','base')]:
        if not (src/tag/'2027'/(f2+'.npz')).exists():continue
        gains=[];people=[]
        for i,f in enumerate([f1,f2]):
            by_seed=[]
            for s in seeds:
                orig=(f=='joint')
                path=Path('private/relations')/tag/f'recent_silent_{s}' if orig else src/tag/str(s)
                q=np.load(path/(f+'.npz'))
                b='base' if y=='local' and not orig else y
                by_seed.append([100/q[d+'/'+x]-100/q[d+'/'+b] for d in ds])
                ids=[q[d+('/uid' if orig else '/id')] for d in ds]
            gains.append([np.mean([t[k] for t in by_seed],0) for k in range(3)])
            people.append(ids)
        rows=[]
        for i,d in enumerate(ds):
            u,l,r=np.intersect1d(people[0][i],people[1][i],return_indices=True)
            mask=~np.isin(people[0][i],u)
            prev=gains[0][i][1,l];nxt=gains[1][i][1,r]
            rows.append(dict(domain=d,matched=len(u),earlier_only=int(mask.sum()),earlier_other=gains[0][i][1,mask].mean(),
                       same_earlier=prev.mean(),same_later=nxt.mean(),corr=np.corrcoef(prev,nxt)[0,1] if prev.std()*nxt.std()>0 else None))
        results[model]=dict(domains=rows,averages={k:float(np.mean([v[k] for v in rows])) for k in ['earlier_other','same_earlier','same_later']})
        print(tag,model,[z['matched'] for z in rows],np.round(list(results[model]['averages'].values()),5),flush=True)
    # A query can move up in reciprocal rank while another falls out of the top ten.
    flips={}
    for j in ('4','5'):
        if not (src/tag/'2027'/('anch'+j+'.npz')).exists():continue
        table={};flips[j]=table
        for d in ds:
            changes=[]
            for s in seeds:
                with np.load(src/tag/str(s)/('anch'+j+'.npz')) as z:
                    a=z[d+'/base'][1];b=z[d+'/joint'][1]
                    diff=100/b-100/a
                    changes.append([int((b<a).sum()),int((b>a).sum()),int((b==a).sum()),
                      int(((b<=10)&(a>10)).sum()),int(((b>10)&(a<=10)).sum()),
                      float(np.maximum(diff,0.).mean()),float(np.minimum(diff,0.).mean())])
            table[d]=dict(zip(['improved','declined','unchanged','entered10','exited10','positive_mrr','negative_mrr'],np.mean(changes,0).tolist()))
    results['attention_rank_changes_per_seed']=flips
    (dst/(tag+'_matched.json')).write_text(json.dumps(results,indent=1))
if __name__=='__main__':
    for tag in sys.argv[1:]:analyse(tag)
