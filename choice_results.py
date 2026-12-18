"""Aggregate only runs with completed test files. Raw data, scores and model state stay private."""
from pathlib import Path
import json,numpy as np,re
import douban_choice as exp
out=exp.report
def metrics(r):
    return 100*np.stack((1/r,r<=10,(r<=10)/np.log2(1+r)),axis=-1)
def summary(x,domains):
    return dict(zip(domains+['avg'],[*(a.mean(0).tolist() for a in x),np.mean([a.mean(0) for a in x],0).tolist()]))
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(name,obj):(out/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')
def mbg():
    domains=['Movies','Books','Games']
    paper={'FedDCSR':[11.38,19.20,12.49],'FedContrastVAE':[7.94,12.87,8.45],'FedSASRec':[7.49,11.71,7.87]}
    runs={}
    for p in sorted(Path('private/mbg-paper').glob('*/run.json')):
        cfg=read(p)
        if cfg['exit']:continue
        txt=(p.parent/'console.log').read_text(encoding='utf8',errors='replace')
        panel=re.findall(r'Panel (\w+) (\w+) ([a-f0-9]{64})',txt)
        name=p.parent.name.split('-')[0]
        xs=[metrics(np.load(p.parent/'src'/(d+'-test.npy'))) for d in domains]
        assert [len(x) for x in xs]==[11654,12149,1444]
        val=re.findall(r'Epoch(\d+) Valid:\s+[^\n]*?\| MRR: ([.\d]+)',txt)
        best=[int(x) for x,s in re.findall(r'Epoch(\d+) Valid:([\s\S]*?)(?=Epoch\d+ Valid:|\| Test:|\Z)',txt) if 'Validation score increased.' in s][-1]
        # The legacy timer counted two idle intervals before the last resume.
        timing=dict(seconds=cfg['seconds'])
        pause=p.parent/'paused-round9.json'
        if pause.exists() and cfg.get('resumed'):
            prior=read(pause)
            timing['wall_span_seconds']=cfg['seconds']
            timing['seconds']=cfg['seconds']-cfg['previous_active_seconds_estimate']+prior['seconds']
            timing['seconds_estimated']=True
        runs[name]=dict(version=cfg['revision'],beta=cfg.get('beta'),**timing,args=cfg['args'],panels=panel[-6:],best=best,validation=val,test=summary(xs,domains))
    if runs:
        assert all(len(r['panels'])==6 and r['panels']==next(iter(runs.values()))['panels'] for r in runs.values())
        write('mbg.json',dict(paper=paper,runs=runs))
        print('MBG',[(a,r['best'],len(r['validation']),np.round(r['test']['avg'],3)) for a,r in runs.items()])
def paired(samples):
    # Resample unique test users, averaging across domains and training seeds first.
    x=np.mean(samples,axis=(0,1))
    draws=np.random.default_rng(42).integers(len(x),size=(2000,len(x)))
    return np.column_stack([x.mean(0),np.quantile(x[draws].mean(1),[.025,.975],axis=0).T]).tolist()
def popularity(root,d):
    f=root/'data'/(d+'_BMM')
    counts=np.bincount(np.loadtxt(f/'train_data.txt',dtype=int)[:,1])
    u,i=np.loadtxt(f/'test_data.txt',dtype=int).T
    assert np.array_equal(u,np.arange(len(u)))
    neg=counts[np.load(f/'test_neg.npy')]
    lo=(neg>counts[i,None]).sum(1)
    hi=(neg>=counts[i,None]).sum(1)+1
    c=np.vstack([np.zeros(3),metrics(np.arange(1,1001)).cumsum(0)])
    return (c[hi]-c[lo])/(hi-lo)[:,None]
def static(history=False):
    config=read(out/'screen.json')
    best='original' if history else config['chosen']
    seeds=[42] if history else config['seeds']
    arms=['FedHCDR','LocalHCDR','FedGNN','LocalGNN']
    if history:arms.extend(["FedMF","LocalMF"])
    if not history:
        arms.extend(['Params','Shuffle'])
        if best!='original':arms+=['DefaultFedHCDR','DefaultLocalHCDR']
    scores={}
    results={}
    for label in arms:
        arm=label.replace('Default','')
        k='original' if 'GNN' in arm or 'Default' in label else best
        scores[label]=[]
        runs=[]
        for seed in seeds:
            p=exp.pathfor(arm,k,seed)
            if history:p=Path('private/bmm-history')/(arm+'-original-42')
            if not (p/'run.json').is_file():return
            paths=[p/'log'/(d+'-ranks.npy') for d in exp.dom]
            if not all(f.exists() for f in paths):return
            x=np.stack([metrics(np.load(f).ravel()) for f in paths])
            assert x.shape==(3,1834,3)
            scores[label].append(x)
            r=read(p/'run.json')
            runs.append(dict(path=p.name,seed=seed,config=k,seconds=r['seconds'],**exp.stats(p),test=summary(x,exp.dom)))
        scores[label]=np.array(scores[label])
        results[label]=dict(runs=runs,mean=summary(scores[label].mean(0),exp.dom))
        print('history' if history else 'base',label,np.round(results[label]['mean']['avg'],4),'MRRs',np.round([x['test']['avg'][0] for x in runs],4))
    if history:
        root=Path("private/bmm-history/src")
        scores['MostPop']=np.stack([popularity(root,d) for d in exp.dom])[None]
        results['MostPop']=dict(mean=summary(scores['MostPop'][0],exp.dom))
        changed={}
        for arm,value in scores.items():
            if arm=='MostPop':ref=np.stack([popularity(exp.old/'work',d) for d in exp.dom])
            else:ref=np.stack([metrics(np.load(exp.oldpath(arm)/'log'/(d+'-ranks.npy')).ravel()) for d in exp.dom])
            changed[arm]=dict(initial=summary(ref,exp.dom),paired=paired(value-ref),restored=results[arm]['mean'])
        write('history-change.json',changed)
        arms.append('MostPop')
    gaps={}
    for a,b in [('FedHCDR',label) for label in arms[1:]]+[('Params','LocalHCDR'),('DefaultFedHCDR','DefaultLocalHCDR'),('FedGNN','LocalGNN')]:
        if a not in scores or b not in scores:continue
        diff=scores[a]-scores[b]
        gaps[a+' - '+b]=dict(by_seed=diff.mean((1,2)).tolist(),paired=paired(diff),by_domain=summary(diff.mean(0),exp.dom))
    write('history.json' if history else 'douban.json',dict(runs=results,gaps=gaps))
if __name__=='__main__':
    mbg()
    if (out/'screen.json').exists():
        static()
        static(True)

