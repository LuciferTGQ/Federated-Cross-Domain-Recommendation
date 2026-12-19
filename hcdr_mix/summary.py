"""Rebuild summary of completed comparisons from local scores; all metrics are percentages."""
import sys,json,re
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from choice_results import metrics,summary
from douban_choice import oldpath,stats
def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def collect(scene):
    domains=['Book','Movie','Music'] if scene=='BMM' else ['Food','Kitchen','Clothing','Beauty']
    root=Path('private/hcdr-v2'+('' if scene=='BMM' else '-fkcb'))
    orig=oldpath('FedHCDR') if scene=='BMM' else Path('private/static/FedHCDR-FKCB')
    runs={}
    scores={}
    for p in [orig]+sorted(root.glob('*-original-*')):
        if not (p/'run.json').exists():continue
        meta=load(p/'run.json')
        if meta.get('exit',0):continue
        key='base-42' if p==orig else p.name.replace('-original-','-')
        logs=p/'log' if (p/'log').is_dir() else p/'work/log'
        a=np.stack([metrics(np.load(logs/(d+'-ranks.npy')).ravel()) for d in domains])
        scores[key]=a
        log=(p/'console.log').read_text(encoding='utf8',errors='replace')
        runs[key]=dict(**stats(p),seconds=meta['seconds'],test=summary(a,domains),weights=re.findall(r'Mixture (.+)',log))
    for p in sorted(root.glob('*/test-*.npy')):
        k=p.parent.name+'/'+p.stem.split('-',1)[1]
        a=np.load(p)
        scores[k]=a
        runs[k]=dict(test=summary(a,domains))
        vf=p.with_name(p.name.replace('test-','valid-'))
        if vf.exists():runs[k]['valid']=summary(np.load(vf),domains)
    gaps={}
    n=scores['base-42'].shape[1]
    rng=np.random.default_rng(42)
    boot=np.stack([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(2000)])/n
    def record(label,y):
        users=y.mean(0)
        ci=np.quantile(boot@users,[.025,.975],axis=0)
        gaps[label]=dict(paired=np.column_stack([users.mean(0),ci.T]).tolist(),by_domain=summary(y,domains))
    for k in scores:
        if k!='base-42' and k.endswith('-42') and '/' not in k:
            record(k+' minus base',scores[k]-scores['base-42'])
    for x,y in [('DP','D'),('DPC','DP'),('D','control/D'),('DPC','control/DP'),('DP','control/DP'),('D','DL'),('DPC','DPO'),('DP','DPO')]:
        key=y if '/' in y else y+'-42'
        if x+'-42' in scores and key in scores:record(x+' minus '+y,scores[x+'-42']-scores[key])
    if all(k+'-42' in scores for k in ['DP','P','D']):
        record('interaction DP-D-P+base',scores['DP-42']-scores['D-42']-scores['P-42']+scores['base-42'])
    for r in root.glob('masked-*'):
        if r.name+'/personal' not in scores:continue
        for q in ('local','graph','encoder','equal','domain','shuffled'):
            if r.name+'/joint_personal' in scores:record(r.name+' joint personal minus '+q,scores[r.name+'/joint_personal']-scores[r.name+'/joint_'+q])
            record(r.name+' personal minus '+q,scores[r.name+'/personal']-scores[r.name+'/'+q])
    for k,z in runs.items():print(scene,k,round(z['valid'],3) if 'rounds' in z else '',np.round(z['test']['avg'],4))
    calibration={p.parent.name:load(p) for p in sorted(root.glob('masked-*/calibration.json'))}
    seconds={p.parent.name:load(p)['seconds'] for p in sorted(root.glob('masked-*/elapsed.json'))}
    return dict(runs=runs,gaps=gaps,calibration=calibration,head_seconds=seconds)
if __name__=='__main__':
    report=dict(metrics=['MRR','HR10','NDCG10'],units='percent',BMM=collect('BMM'),FKCB=collect('FKCB'))
    Path('hcdr_mix/results.json').write_text(json.dumps(report,indent=2),encoding='utf8')
