"""Frozen-catalog, paired analysis; never pool MBG or uncovered targets into these metrics."""
from shift_drift import domains,metrics,Path,np,json,seeds
from relation_report import estimate
import csv
base=Path('private/coverage')
scores=[];contrasts=[];moves=[]
def write(path,header,rows):
    with (base/path).open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
def read(p,k):
    with np.load(p) as z:return {a[len(k):]:z[a] for a in z.files if a.startswith(k)}
def summarize(tag,j):
    idx={};store={};ds=domains(tag)
    def add(d,name,s,r):
        assert r.shape==(2,len(idx[d])) and r.min()>=1
        store.setdefault(name,{}).setdefault(s,{})[d]=r
    for d in ds:
        for s in seeds:
            f=base/'head'/tag/(d+str(s))
            q=read(str(f)+'_risks.npz',j+'/')
            stage=read(str(f)+'_slots.npz',j+'/')
            assert np.array_equal(q['long'],stage['long'])
            idx.setdefault(d,q['id'])
            assert np.array_equal(idx[d],q['id']) and len(np.unique(q['id']))==len(q['id'])
            for name,r in {**q,**stage}.items():
                if name in ('id','active','gap','joint_gate'):continue
                add(d,name,s,r)
                if name in ('joint','admit','order','split','long','recent'):
                    a,b=q['local'][1],r[1]
                    both=(a<=10)&(b<=10)
                    moves.append([tag,j,d,s,name,len(a),int(q['active'].sum()),int(sum(a<=128)),
                        int(sum((a>10)&(b<=10))),int(sum((a<=10)&(b>10))),
                        int(sum(both&(b<a))),int(sum(both&(b>a)))])
            prev=read(Path('private/stability')/tag/str(s)/(d+'_residual.npz'),j+'/')
            assert np.array_equal(prev['id'],idx[d])
            for name in ('local','joint','base','swapped'):add(d,'prior.'+name,s,prev[name])
        no=read(base/'TimeOnly'/tag/(d+'_replay.npz'),j+'/')
        assert np.array_equal(no['id'],idx[d])
        for k in ['rolling','local','joint']:add(d,'TimeOnly.'+k,0,no[k])
        if tag!='expanded':continue
        for name in ['SeqHCDR','FedDCSR','FairFRL']:
            home=base/name/'42'
            a=read(home/(d+'_replay.npz'),j+'/')
            assert np.array_equal(a['id'],idx[d])
            if name!='SeqHCDR':
                with np.load(home/(d+'_native512.npz')) as z:
                    a['native']=z[j]
                    if j=='4':
                        assert np.array_equal(z['strict'],np.load(home/'src'/(d+'-test.npy')).ravel())
            for k in ['native','rolling','local','joint']:add(d,name+'.'+k,42,a[k])
    names=list(store);rows={};ids=list(idx.values())
    for name in names:
        arrays=[]
        for s,items in store[name].items():
            arrays.append([metrics(items[d]) for d in ds])
        avg=[np.mean(x,0) for x in zip(*arrays)]
        rows[name]=avg
        for s,X in [*zip(store[name],arrays),('mean',avg)]:
            y=[x.mean(1) for x in X]
            for d,v in zip(ds+['macro'],y+[np.mean(y,0)]):
                scores.append([tag,j,d,name,s,len(store[name]),len(idx[d]) if d!='macro' else sum(map(len,ids)),*np.round(v.ravel(),7)])
            if s=='mean' and (name in ('local','joint','long','order','admit','split','split_swap','swapped','prior.joint') or name.startswith('TimeOnly.') or name.endswith('.native') or name.endswith('.joint')):
                print(tag,j,name,*np.round(np.mean(y,0)[1],5))
    plan=[(k,'local') for k in ('long','recent','mean','fixed','joint','risk_mean','consensus','admit','order','split')]
    plan+=[('joint','swapped'),('joint','fixed'),('joint','consensus'),('joint','prior.joint'),
           ('long','long_swap'),('order','order_swap'),('admit','admit_swap'),('split','split_swap'),
           ('split','joint'),('prior.joint','prior.local'),('prior.joint','prior.swapped'),
           ('TimeOnly.joint','TimeOnly.local'),('prior.base','TimeOnly.rolling'),
           ('prior.local','TimeOnly.local'),('prior.joint','TimeOnly.joint')]
    if tag=='expanded':
        plan+=[('SeqHCDR.'+k,a+'.'+k) for k in ('native','rolling','local','joint') for a in ('FedDCSR','FairFRL')]
        plan+=[(a+'.joint',a+'.local') for a in ('SeqHCDR','FairFRL','FedDCSR')]
    mask=[np.ones(len(t),bool) for t in ids]
    for h,m in enumerate(('MRR','HR10','NDCG10')):
        pairs={(a,b):([v[:,:,h] for v in rows[a]],[v[:,:,h] for v in rows[b]]) for a,b in plan}
        for (a,b),result in estimate(pairs,ids,mask).items():
            contrasts.append([tag,j,a,b,m,*np.round(np.ravel(result),7)])
            if (a,b) in [('split','local'),('joint','local'),('prior.local','TimeOnly.local'),('SeqHCDR.joint','FairFRL.joint')]:
                print(tag,j,a,b,m,*np.round(result[1],5))
if __name__=='__main__':
    for t in ['expanded','douban']:
        for j in ['4','5']:summarize(t,j)
    write('ranking.csv',['data','period','domain','arm','seed','runs','queries']+[p+'_'+m for p in ['999','full'] for m in ['MRR','HR10','NDCG10']],scores)
    write('paired.csv',['data','period','left','right','metric']+[p+'_'+m for p in ['999','full'] for m in ['delta','lower','upper']],contrasts)
    write('moves.csv',['data','period','domain','seed','arm','queries','has_source','local_top128','enter10','exit10','both_improve','both_decline'],moves)
