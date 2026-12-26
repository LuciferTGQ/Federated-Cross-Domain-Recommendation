"""Attribution by account, availability of a direct external edge and local recency.
Group query weights are constant across seeds. Repeated accounts resampled together.
"""
from ev_report import *
from ev_signals import file
from ev_transport import cache
from ev_fit import rm
def bundle(tests_to_join):
    arrays=defaultdict(list)
    for test in tests_to_join:
        tag,js=tests[test];t=rm.folds[tag][0]
        for d,j in frames(tag,js):
            p=pack(test,d,j,'choice')
            with np.load(file(t,d,j,42)) as f:
                assert np.array_equal(p['uid'][0],f['uid'])
                arrays['edge'].append(f['real_x'][:,0]>0)
            for name in ['uid','active']:arrays[name].append(p[name][0])
            for name in ['twin','plus','flat_plus','plus_swap','plus_shuffle','local','local_knn','local2','direct','lk','kl','learn','learn_shuffle','learn_swap','joint','joint_swap','person','person_shuffle','element','element_shuffle','element_swap','wrong_choice','constant','no_user','no_item','ungated']:
                x=metrics(p[name])
                if x.ndim==4:x=x.mean(1)
                arrays[name].append(x)
            if 'historical' in p or 'old_safe' in p:
                arrays['legacy_safe'].append(metrics(p['historical' if 'historical' in p else 'old_safe']))
    return {k:np.concatenate(v,axis=0 if k in ('uid','edge','active') else 1) for k,v in arrays.items()}
def report_groups():
    dest=home/'report_choice';dest.mkdir(parents=True,exist_ok=True)
    rows=defaultdict(list)
    combos={'Amazon_original':['a17','a18','return'],'Douban_original':['d16','d17'],
        'Amazon_revisit':['ar17'],'Douban_revisit':['dr16','dr17']}
    for scope,keys in combos.items():
        data=bundle(keys)
        uid=data.pop('uid');edge=data.pop('edge');recent=data.pop('active')
        for name,sel in [('all',np.ones(len(uid),bool)),('direct',edge),('no_direct',~edge),
                         ('active',recent),('inactive',~recent)]:
            if not sel.any():continue
            x={k:v[:,sel] for k,v in data.items()}
            for k,v in x.items():
                rows['group'].append([scope,name,sel.sum(),len(np.unique(uid[sel])),k,*np.round(v.mean((0,1)),7)])
            contrasts=[('local2','local'),('local2','local_knn'),('local2','legacy_safe'),('joint','local2'),('joint','joint_swap'),
                       ('learn','local2'),('learn','learn_swap'),('learn','learn_shuffle'),('constant','local2'),('person','local2'),
                       ('person','person_shuffle'),('element','local2'),('element','local'),('element','legacy_safe'),
                       ('element','joint'),('element','person'),('element','constant'),('element','element_swap'),
                       ('element','wrong_choice'),('element','element_shuffle'),('element','no_user'),('element','no_item'),
                       ('element','ungated'),('lk','local2'),('kl','local2'),('direct','local2')]
            contrasts.extend([('twin','local2'),('element','twin'),('plus','twin'),('plus','plus_shuffle'),('plus','plus_swap'),('plus','flat_plus')])
            compare(scope,name,x,uid[sel],rows,contrasts)
            for arm in ['joint','element','learn','plus']:
                for ref in ['twin' if arm=='plus' else 'local2',arm+'_swap']+([arm+'_shuffle'] if arm!='joint' else []):
                    diff=(x[arm]-x[ref]).mean(0)[:,0]
                    who,inv=np.unique(uid[sel],return_inverse=True)
                    delta=np.bincount(inv,weights=diff);count=np.bincount(inv)
                    ix=np.argsort(-np.abs(delta))[:5]
                    rows['leverage'].append([scope,name,arm,ref,len(diff),len(who),sum(delta>0),sum(delta<0),
                        np.round(diff.mean(),7),np.round((delta.sum()-delta[ix].sum())/(len(diff)-count[ix].sum()),7)])
        print(scope,len(uid),len(np.unique(uid)),flush=True)
    for k,columns in [('pairs','scope group n accounts arm reference metric delta low high seed42 seed2026 seed2027 min_delete max_delete'),
        ('group','scope group n accounts arm MRR HR10 NDCG10'),('leverage','scope group arm reference n accounts up down delta drop_five_largest_abs_accounts')]:
        with (dest/('joint_'+k+'.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(columns.split());w.writerows(rows[k])
if __name__=='__main__':report_groups()
