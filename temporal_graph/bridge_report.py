"""Report every arm against both identical-budget local training and its own muted path."""
import numpy as np,sys,json,csv
from collections import defaultdict
import bridge_edges as ed
from credit_report import bootstrap
from credit_model import write
from sparse_summary import metrics
root=ed.root
def resolve(tag,t,d,s):
    path=root/tag/t/d/str(s)
    if tag=='choice' and not all(v['ok'] for v in json.loads((path/'fit.json').read_text()).values()):
        path=root/'choice_refit'/t/d/str(s)
        assert all(v['ok'] for v in json.loads((path/'fit.json').read_text()).values())
    return path
def load(t,d,s,j,extra):
    path=f'{t}/{d}/{s}/{j}.npz'
    with np.load(root/'rank'/path) as f:
        uid=f['uid'];n=int(f['all_n']);act=f['active'];gate=f['gates']
        ranks={k:f[k] for k in f if k not in ('scores','col','uid','all_n','active','gates','seconds')}
    for tag in extra:
        with np.load(resolve(tag,t,d,s)/f'{j}.npz') as f:ranks.update({tag+'_'+k:f[k] for k in f})
    X={k:metrics(v) for k,v in ranks.items()}
    return uid,n,act,gate,X
def analyze(t,j,extra,rows):
    ids=[];tot=0
    ds=ed.domains[t]
    groups=defaultdict(list)
    for d in ds:
        result=[]
        for s in ed.seeds:
            uid,n,act,g,X=load(t,d,s,j,extra)
            if not result:
                ids.append(uid);tot+=n
            else:assert np.array_equal(uid,ids[-1])
            result.append(X)
            q=np.flatnonzero(act)
            bins=np.array_split(q[np.argsort(g[q],kind='stable')],3)
            for label,i in zip(['active','low','mid','high'],[q]+bins):
                rows['gates'].append([t,j,d,s,label,len(i),g[i].mean(),g[i].std(),
                     *(X['real'][i]-X['off'][i]).mean(0),*(X['unit'][i]-X['off'][i]).mean(0)])
        for k in result[0]:groups[k].append(np.stack([r[k] for r in result]))
    byseed={};avg={}
    for k,v in groups.items():
        avg[k]=[a.mean(0) for a in v]
        per=[a.mean(1) for a in v]
        byseed[k]=np.mean(per,0)
        for d,x in zip(ds+['macro','micro','all_micro'],per+[byseed[k],np.concatenate(v,1).mean(1),sum(a.sum(1) for a in v)/tot]):
            for seed,y in zip(ed.seeds+['mean'],[*x,x.mean(0)]):rows['scores'].append([t,j,d,seed,k,*np.round(y,8)])
        if k in ['warm','real','local','wrong','trust_prefix','trust_long','sparse_real','choice_real','choice_joint','choice_fixed']:
            print(t,j,k,byseed[k].mean(0).round(5),flush=True)
    point,boot=bootstrap(ids,avg,list(avg))
    pairs=[]
    for a in avg:
        ref='raw_local' if 'raw_' in a else 'local'
        if a!=ref:pairs.append((a,ref))
    for a in ['real','raw_real','trust_prefix','trust_long','sparse_real','sparse_raw_real','feedback_real','feedback_protect','choice_real','choice_joint','choice_fixed']:
        if a not in avg:continue
        prefix=a[:-4] if a.endswith('real') else ''
        choices=[prefix+k for k in ['off','wrong','mean','shuffle','swap','unit','warm','real','nosource','flat','nogru']]
        if a.startswith('trust'):choices=['trust_wrong','trust_long','trust_threshold','trust_support','real']
        if a.startswith('sparse') and 'raw_' not in a:choices.extend(['trust_prefix','trust_long','real','stats'])
        if a=='sparse_raw_real':choices.extend(['raw_real','raw_warm'])
        if a.startswith('feedback'):choices=['trust_prefix','trust_threshold','trust_long','feedback_shuffle','feedback_random','real']
        if a.startswith('choice'):
            choices=['trust_prefix','trust_long','real','stats','sparse_real','choice_fixed','choice_wrong','choice_real']
            if a=='choice_real':choices+=['choice_mean','choice_shuffle']
            if a=='choice_joint':choices+=['choice_joint_fixed','choice_joint_wrong']
        for c in choices:
            if c in avg and a!=c:pairs.append((a,c))
    accounts=np.unique(np.concatenate(ids))
    for a,c in dict.fromkeys(pairs):
        lo,hi=np.percentile(boot[a]-boot[c],[2.5,97.5],axis=0)
        delta=byseed[a]-byseed[c]
        deleted=np.zeros((len(accounts),3))
        for u,va,vb in zip(ids,avg[a],avg[c]):
            change=va-vb
            deleted+=change.mean(0)/3
            deleted[np.searchsorted(accounts,u)]+=(change.mean(0)-change)/(len(u)-1)/3
        for i,k in enumerate(['MRR','HR10','NDCG10']):
            rows['pairs'].append([t,j,a,c,k,*np.round([point[a][i]-point[c][i],lo[i],hi[i],*delta[:,i],
                 deleted[:,i].min(),deleted[:,i].max()],8),int(sum(delta[:,i]>1.e-10))])
def breakdown(t,extra,tab):
    # Matched queries = same user and same domain with a second, distinct event.
    for d in ed.domains[t]:
        info={}
        for j in (5,6):
            z=ed.load(t,d,j)
            edge=json.loads((ed.directory(t,d,j)/'done.json').read_text())
            E=[v for v in edge if v['kind']=='real']
            results=[load(t,d,s,j,extra) for s in ed.seeds]
            uid,n,act,_,x=results[0]
            info[j]=(uid,{k:np.stack([a[-1][k] for a in results]) for k in x})
            tab['cohort'].append([t,j,d,len(z['uid']),len(z['item']),int(z['n']),len(uid),n,int(act.sum()),
                                   sum(h['edges'] for h in E),sum(h['index_weight_bytes'] for h in E)])
            if 'choice' in extra:
                for s in ed.seeds:
                    cfg=resolve('choice',t,d,s)
                    rec=json.loads((cfg/f'{j}.json').read_text())
                    h=json.loads((cfg/'fit.json').read_text())
                    b=json.loads((root/'sparse'/t/d/str(s)/f'{j}.json').read_text())
                    names=[u for u in ed.domains[t] if u!=d]
                    for k,g in enumerate(rec['weight']):
                        tab['weights'].append([t,j,d,s,names[k],rec['alpha'],b['mean'],b['sd'],g['fixed'],g['mean'],g['sd'],
                            h['personal']['n'],int(any(r.get('refined',False) for r in h.values()))])
        for j in (5,6):
            ids,v=info[j];loc=v['local']
            match=np.isin(ids,info[6][0])
            assert match.sum()==len(info[6][0])
            for a in ['real','sparse_real','trust_prefix','trust_long','feedback_real','choice_real','choice_joint','choice_fixed','stats']:
                if a not in v:continue
                for label,sel in [('matched',match),('all',np.ones(len(ids),bool))]:
                    y=v[a][:,sel];x=loc[:,sel];change=y-x
                    first=(x[:,:,0]==100)|(y[:,:,0]==100)
                    enter=(y[:,:,1]>x[:,:,1]);exit_=(y[:,:,1]<x[:,:,1])
                    tab['movement'].append([t,j,d,label,a,int(sel.sum()),*np.round(change.mean((0,1)),8),
                       int(enter.sum()),int(exit_.sum()),int((first&(change[:,:,0]!=0)).sum()),
                       (first*change[:,:,0]).mean(),(~first*change[:,:,0]).mean()])
def main(args):
    out=root/('results_'+('_'.join(args) if args else 'dense'))
    out.mkdir(exist_ok=True)
    tab=defaultdict(list)
    for t in ed.domains:
        for j in (5,6):analyze(t,j,args,tab)
        breakdown(t,args,tab)
    for path in sorted((root/'models').glob('*/*/*/*/done.json')):
        rec=json.loads(path.read_text())
        tab['training'].append([rec[k] for k in ['data','domain','seed','arm','epochs','users','transitions','seconds','peakMB']])
    fields={'scores':'data period domain seed arm MRR HR10 NDCG10',
            'pairs':'data period arm reference metric delta low high seed42 seed2026 seed2027 min_delete max_delete positive',
            'gates':'data period domain seed band n gate_mean gate_sd dMRR dHR dNDCG unit_MRR unit_HR unit_NDCG',
            'movement':'data period domain group arm queries dMRR dHR10 dNDCG10 enter3 exit3 top1_changed3 dMRR_first dMRR_rest',
            'weights':'data period domain seed source neural_weight hybrid_mean hybrid_sd fixed personal_mean personal_sd fit_active double_refit',
            'cohort':'data period domain accounts prefix_events items covered queries active real_edges payload_bytes',
            'training':'data domain seed arm epochs users transitions seconds peak_MB'}
    for k in tab:write(out,k,fields[k],tab[k])
if __name__=='__main__':main(sys.argv[1:])
