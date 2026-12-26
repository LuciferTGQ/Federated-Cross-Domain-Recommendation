"""Aggregate per-query ranks across seeds before resampling the same accounts."""
import sys,csv,json
from collections import defaultdict
import numpy as np
from ev_fit import path,frames,tests,home,seeds
from sparse_summary import metrics
from rel_report import compare
def pack(test,d,j,sub):
    data=defaultdict(list)
    for s in seeds:
        with np.load(path(test,s,d,j)) as a:
            for k in a:data[k].append(a[k])
        for layer in (['gain','order','choice','mirror'] if sub=='choice' else ['gain','order'] if sub=='order' else [sub] if sub else []):
            with np.load(path(test,s,d,j,layer)) as a:
                for k in a:data[k].append(a[k])
    panels={k:np.stack(v) for k,v in data.items()}
    return panels
def report(test,sub=None):
    tag,js=tests[test]
    panels=[(d,j,pack(test,d,j,sub)) for d,j in frames(tag,js)]
    rows=defaultdict(list)
    for field,choose in [('pool',lambda d,j:True)]+[(d0,lambda d,j,x=d0:x==d) for d0 in sorted(set(a[0] for a in panels))]+[(str(j0),lambda d,j,x=j0:x==j) for j0 in js]:
        blocks=[z for d,j,z in panels if choose(d,j)]
        p={k:np.concatenate([z[k] for z in blocks],-1) for k in blocks[0]}
        uid=p.pop('uid')[0];active=p.pop('active')[0]
        m={k:metrics(v).mean(1) if v.ndim==3 else metrics(v) for k,v in p.items()}
        for name,sel in [('all',np.ones(len(uid),bool)),('recent',active),('inactive',~active)]:
            if not sel.any():continue
            x={k:v[:,sel] for k,v in m.items()}
            for k,v in x.items():
                a=v.mean(1)
                rows['results'].append([test,field,name,int(sel.sum()),k,*np.round(a.mean(0),8)])
                if field=='pool':
                    for s,w in zip(seeds,a):rows['seeds'].append([test,name,s,k,*np.round(w,8)])
            if field!='pool':continue
            pairs=[('local_knn','local'),('legacy','local'),('historical','local')]
            for k in ('raw','check','both','clock','adaptive'):
                pairs.extend((k,b) for b in ('local_knn',k+'_swap'))
            pairs.extend(('adaptive',b) for b in ('local','historical','permutations','null_fit','both','clock','raw','drop_raw','drop_check'))
            if sub:
                for u in ['residual','guard','surplus']:
                    pairs.extend((u,b) for b in ('local','local_knn','adaptive','historical','raw',u+'_swap',u+'_shuffle',u+'_fixed','old_safe'))
            if sub in ('order','choice'):
                pairs.extend([('local2','local_knn'),('local2','local'),('local2','historical'),('local2','old_safe')])
                for k in ('learn','time','joint','lk','kl','direct'):
                    pairs.extend((k,b) for b in ('local2',k+'_swap'))
                pairs.extend(('learn',b) for b in ('local','local_knn','learn_shuffle','wrong_fit','time','joint','direct','without_lk','without_kl','without_direct'))
                pairs.extend(('joint',b) for b in ('local','local_knn','direct','time'))
            if sub=='choice':
                for arm in ['person','element','constant']:
                    pairs.extend((arm,b) for b in ['local2','local','local_knn',arm+'_swap','historical','old_safe','joint'])
                for arm in ['person','element']:
                    pairs.extend((arm,b) for b in ['constant',arm+'_shuffle'])
                pairs.extend(('element',b) for b in ['wrong_choice','person','ungated','no_user','no_item','learn'])
                pairs.extend(('joint',b) for b in ['historical','old_safe'])
                pairs.extend(('learn',b) for b in ['historical','old_safe'])
                pairs.extend([('twin','local2'),('twin','local'),('element','twin'),('flat_plus','twin')])
                pairs.extend(('plus',b) for b in ['local2','element','twin','flat_plus','plus_shuffle','plus_swap'])
            compare(test,name,x,uid[sel],rows,pairs)
            for k in ['adaptive','guard','residual','surplus','learn','joint','element','person','constant']:
                if k not in x:continue
                baseline=x['local2' if k in ('learn','joint','element','person','constant') else 'local_knn']
                a=x[k][:,:,0].mean(0)-baseline[:,:,0].mean(0)
                ys=x[k][:,:,1]-baseline[:,:,1]
                rows['moves'].append([test,name,k,len(a),int((a>0).sum()),int((a<0).sum()),int((ys>0).sum()),int((ys<0).sum()),np.round(np.mean(np.clip(a,-10,10)),8)])
    print(test,flush=True)
    for k in ('local','local_knn','historical','legacy','raw','check','both','clock','adaptive','adaptive_swap','permutations','old_safe','guard','residual','surplus','local2','direct','lk','kl','joint','learn','learn_swap','learn_shuffle','constant','person','element','element_swap','element_shuffle'):
        for row in rows['results']:
            if row[1:3]==['pool','all'] and row[4]==k:
                print(k,*np.round(row[-3:],4))
    return rows
def output(tags,sub=None):
    folder=home/('report_'+(sub or 'first'));folder.mkdir(exist_ok=True)
    sets=[report(t,sub) for t in tags]
    for k,columns in [('results','test scope group n arm MRR HR10 NDCG10'),('pairs','test group n accounts arm reference metric delta low high seed42 seed2026 seed2027 min_delete max_delete'),('seeds','test group seed arm MRR HR10 NDCG10'),('moves','test group arm n up down enter10_three exit10_three cap10')]:
        with (folder/(k+'.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(columns.split())
            for r in sets:w.writerows(r[k])
if __name__=='__main__':
    output(sys.argv[2:] or list(tests)[:5],None if sys.argv[1]=='first' else sys.argv[1])
