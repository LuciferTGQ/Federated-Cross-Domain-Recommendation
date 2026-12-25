"""Identity-paired comparisons on exactly the original first queries, including unavailable targets."""
from renew_history import *
from sparse_summary import metrics
from relation_report import estimate
import csv,json
pub=root/'summary'
pub.mkdir(exist_ok=True)
scores=[];diff=[];changes=[];source=[];logs=[]
def write(f,cols,rows):
    with (pub/(f+'.csv')).open('w',newline='',encoding='utf8') as w:
        c=csv.writer(w);c.writerow(cols.split());c.writerows(rows)
def get(year,d):
    z=load(year,d);idx=z['row'];ids=z['uid'][idx]
    y=z['y'];old=(y>=0)&(y<z['n0']);added=y>=z['n0']
    dest=root/'rank'/str(year)/d
    r={};q=np.flatnonzero(y>=0)
    def save(name,ix,v):
        item=np.zeros(len(ids),'i');item[ix]=v;r[name]=item
    with np.load(dest/'local.npz') as f:
        assert np.array_equal(q,f['q'])
        for k in ['native','knn','stats','local']:
            save(k,q,f[k][0]);save(k+'_restrict',q,f[k][1])
    earlier=np.load(Path('private/coverage/SeqHCDR/42')/(d+'_replay.npz'))
    origin='4' if year==2017 else '5'
    assert np.array_equal(earlier[origin+'/id'],ids[old])
    assert np.array_equal(y[old],np.load(Path('private/personal/expanded')/(d+origin)/'q.npz')['c'][:,0])
    for k in ['native','local','joint']:save('archive_'+k,old,earlier[origin+'/'+k][1])
    for channel,pre in [('', ''),('_fresh','fresh.')]:
        with np.load(dest/('transfer'+channel+'.npz')) as v:
            assert np.array_equal(r['local'][q],v['local'])
            for k in v.files:
                if k.startswith('from_'):
                    a=v['local'];b=v[k]
                    source.append([year,d,k[5:],pre or 'historical',len(q),int(((a>10)&(b<=10)).sum()),int(((a<=10)&(b>10)).sum()),*np.round((metrics(b)-metrics(a)).mean(0),7)])
                elif k not in ('gate','active','confirmed','local'):save(pre+k,q,v[k])
            use=np.zeros(len(ids),bool);use[q]=v['active'].any(1)
    masks=dict(all=np.ones(len(y),bool),covered=y>=0,old=old,added=added,aligned=use)
    for name,t in r.items():
        if name.startswith('archive') or name.endswith('restrict'):continue
        comp=r[name+'_restrict'] if name+'_restrict' in r else r['local']
        a=(comp>0)&(comp<=10);b=(t>0)&(t<=10)
        changes.append([year,d,name,'restricted' if name+'_restrict' in r else 'local',len(y),int(a.sum()),int(b.sum()),int((~a&b&old).sum()),int((~a&b&added).sum()),int((a&~b&old).sum()),int((a&~b&added).sum())])
    return ids,masks,{k:metrics(t.clip(min=1))*(t>0)[:,None] for k,t in r.items()}
def run(year):
    ids,masks,results=zip(*(get(year,d) for d in domains))
    for part in masks[0]:
        use=[m[part] for m in masks]
        for k in results[0]:
            if part in ['added','aligned','covered'] and (k.startswith('archive') or k.endswith('restrict')):continue
            x=[z[k][u] for z,u in zip(results,use)]
            m=[v.mean(0) for v in x];n=sum(map(len,x))
            for d,v,num in zip(domains+['macro','micro'],m+[np.mean(m,0),np.concatenate(x).mean(0)],list(map(len,x))+[n,n]):
                scores.append([year,part,d,k,num,*np.round(v,7)])
            if part in ('covered','all') and k in ('native','archive_native','archive_local','local_restrict','knn','stats','local','long','fresh.long','admit_confirm','fresh.admit_confirm'):
                print(year,part,k,'macro',np.mean(m,0).round(4),'micro',np.concatenate(x).mean(0).round(4),flush=True)
        if part not in ('all','covered','old','added'):continue
        plan=[('local','stats'),('local','knn'),('fresh.long','long')]
        for pre in ('','fresh.'):
            plan +=[(pre+a,pre+b if b!='local' else b) for a,b in [('long','local'),('long','swap'),('long','fixed'),('admit_confirm','local'),('admit_confirm','long'),('admit_confirm','admit_random'),('admit_confirm','admit_swap')]]
        if part=='all':plan+=[(k,k+'_restrict') for k in ('native','local','stats')]
        if part in ['old','all']:plan+=[('native','archive_native'),('local','archive_local'),('local_restrict','archive_local')]
        for h,key in enumerate(('MRR','HR10','NDCG10')):
            # Reuse the two-output account bootstrap for the macro estimand.
            def pack(k):return [np.broadcast_to(x[k][:,h],(2,len(x[k]))) for x in results]
            for (a,b),ci in estimate({(a,b):(pack(a),pack(b)) for a,b in plan},ids,use).items():
                diff.append([year,part,key,a,b,*np.round(ci[0],7)])
if __name__=='__main__':
    for year in (2017,2018):run(year)
    for f in sorted((root/'train'/'42').glob('*/*/done.json')):
        q=json.loads(f.read_text());logs.append([q['year'],q['d'],q['seed'],q['epochs'],round(q['seconds'],1),round(q['peakMB']),*np.round(q['covered'],7)])
    write('scores','year group domain method queries MRR HR10 NDCG10',scores)
    write('paired','year group metric left right delta lo hi',diff)
    write('moves','year domain arm control size initial final enter_existing enter_added lost_existing lost_added',changes)
    write('source','year domain origin channel covered enter exit dMRR dHR10 dNDCG10',source)
    write('runtime','year domain seed rounds seconds peak_MB MRR HR10 NDCG10',logs)
