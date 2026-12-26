"""Paired inference. Average seeds before re-sampling accounts across domains."""
from pathlib import Path
import numpy as np,sys,csv,json
from collections import defaultdict
from sparse_summary import metrics
from rel_model import folds,ed,run,setting,available
pub=run/'tables'
def write(name,header,lines):
    pub.mkdir(exist_ok=True,parents=True)
    with (pub/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(header.split());w.writerows(lines)
def packet(tag,j,d):
    cols=defaultdict(list)
    for s in ed.seeds:
        for sub in ['pred','extra']:
            path=run/sub/tag/str(s)/f'{d}{j}.npz'
            if sub=='extra' and not path.exists():continue
            with np.load(path) as f:
                for k in f:cols[k].append(f[k])
    return {k:np.stack(v) for k,v in cols.items()}
def compare(tag,group,m,uid,tab,contrasts):
    # Common annual account ID across all client domains.
    contrasts=[(a,b) for a,b in contrasts if a in m and b in m]
    totals=np.stack([m[a]-m[b] for a,b in contrasts],2)
    accounts,idx=np.unique(uid,return_inverse=True)
    n=len(idx);size=np.bincount(idx)
    vals=np.zeros((len(accounts),len(contrasts),3));np.add.at(vals,idx,totals.mean(0))
    live=(vals!=0).any((1,2));x=vals[live].reshape(live.sum(),-1)
    bins,freq=np.unique(size[~live],return_counts=True)
    w=np.r_[np.ones(len(x)),freq]/len(accounts)
    g=np.random.default_rng(60228)
    b=[]
    for i in range(20):
        weights=g.multinomial(len(accounts),w,size=100)
        b.append(weights[:,:len(x)]@x/(weights@np.r_[size[live],bins])[:,None])
    bounds=np.percentile(np.vstack(b),[2.5,97.5],axis=0).reshape(2,len(contrasts),3)
    leave=(vals.sum(0)-vals)/(n-size)[:,None,None]
    seed=totals.mean(1)
    for k,(a,ref) in enumerate(contrasts):
        for i,me in enumerate(['MRR','HR10','NDCG10']):
            y=seed[:,k,i]
            tab['pairs'].append([tag,group,n,len(accounts),a,ref,me,*np.round([y.mean(),*bounds[:,k,i],
                *y,leave[:,k,i].min(),leave[:,k,i].max()],8)])
def inspect(tag,when,d,items,tab):
    matrix={k:np.concatenate([p[k] for p in items],1) for k in items[0]}
    uid=matrix['uid'][0];recent=matrix['active'][0]
    scores={k:metrics(v) for k,v in matrix.items() if k not in ['uid','active','prob','value'] and not k.startswith('ll_')}
    for name,take in [('all',recent|~recent),('recent',recent),('inactive',~recent)]:
        if not take.any():continue
        sel={k:v[:,take] for k,v in scores.items()}
        for a,x in sel.items():
            means=x.mean(1)
            tab['scores'].append([tag,when,d,name,take.sum(),a,*np.round(means.mean(0),8)])
            if d=='micro' or name=='all':
                for s,r in zip(ed.seeds,means):
                    tab['seeds'].append([tag,when,d,name,take.sum(),s,a,*np.round(r,8)])
        if when!='pool':continue
        cont=[('cal','base'),('local','cal'),('local','scalar')]
        for k in ['gru','vote','joint']:
            a=k+'_rel'
            for ref in ['local',k+'_fixed',k+'_swap',k+'_wrong',k+'_shuffle',k+'_rule']:
                cont.append((a,ref))
        cont.extend([('joint_rel',k) for k in ['base','cal','vote_rel','gru_rel']])
        for a in ['safe','select','protected','hybrid','split']:
            cont.extend((a,k) for k in ['local','base','cal','joint_rel',a+'_wrong',a+'_swap',a+'_shuffle',a+'_fixed',a+'_vote',a+'_gru'])
        cont.extend([('safe',b) for b in ['select','split','safe_hard','vote_rule','safe_prior']])
        compare(tag,name,sel,uid[take],tab,cont)
        for k,y in matrix.items():
            if k not in sel or k in ['base','cal','scalar','local']:continue
            a=matrix['local'][:,take];b=y[:,take]
            tab['flips'].append([tag,name,k,take.sum(),int(((b==1)&(a>1)).sum()),int(((b>1)&(a==1)).sum()),
               int(((b<=10)&(a>10)).sum()),int(((b>10)&(a<=10)).sum())])
    for label,mask in [('recent',recent),('inactive',~recent),('low',matrix['prob']<.5),('high',matrix['prob']>=.5)]:
        take=(matrix['base']<=512)&mask
        if not take.any():continue
        tab['quality'].append([tag,when,d,label,int(take.sum()),*np.round(
            [matrix['prob'][take].mean(),matrix['value'][take].mean(),
             (matrix['ll_local']-matrix['ll_base'])[take].mean(),
             *[(matrix['ll_'+k]-matrix['ll_local'])[take].mean() for k in ('gru','vote','joint')]],8)])
def main(tags):
    tab=defaultdict(list)
    for tag in tags:
        t,_,js=folds[tag];full=[]
        for j in js:
            cols=[]
            for d in ed.domains[t]:
                if not available(t,d,j):continue
                v=packet(tag,j,d);cols.append(v)
                inspect(tag,j,d,[v],tab)
            inspect(tag,j,'micro',cols,tab)
            full.extend(cols)
        inspect(tag,'pool','micro',full,tab)
        for s in ed.seeds:
            fit=json.loads(setting(tag,s).read_text())
            for k,v in fit.items():
                if isinstance(v,dict):
                    tab['fits'].append([tag,s,k,sum(fit['n']),fit['through'],fit['peakMB'],fit['seconds'],v['status'],json.dumps(v['coef'])])
            path=run/'inject'/('a18' if tag=='return' else tag)/f'{s}.json'
            if path.exists():
                for k,v in json.loads(path.read_text()).items():
                    if isinstance(v,dict):
                        params=json.loads(path.read_text())
                        tab['fits'].append([tag,s,k,sum(fit['n']),fit['through'],params['peakMB'],params['seconds'],v['status'],json.dumps(v['coef'])])
        print('summarized',tag,flush=True)
    write('scores','fold window domain group n arm MRR HR10 NDCG10',tab['scores'])
    write('seeds','fold window domain group n seed arm MRR HR10 NDCG10',tab['seeds'])
    write('pairs','fold group n accounts arm reference metric delta low high seed42 seed2026 seed2027 min_delete max_delete',tab['pairs'])
    write('quality','fold window domain group rows3 mean_gate recent_value local_gain gru_gain vote_gain joint_gain',tab['quality'])
    write('flips','fold group arm n new1 lost1 new10 lost10',tab['flips'])
    write('fits','fold seed arm train_hits through peakMB seconds fit_status coefficients',tab['fits'])
if __name__=='__main__':main(sys.argv[1:] or list(folds))
