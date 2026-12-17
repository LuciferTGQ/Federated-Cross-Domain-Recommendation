"""Two by two experiment, with and without federation or HCL. Preserve the original forward path."""
import json,sys
import numpy as np
import douban_choice as exp
from choice_results import summary,metrics,paired
screen=json.loads((exp.report/'screen.json').read_text())
key=screen['chosen']
lam,gamma,lr,delay=screen['config'][key]
exp.cfg['noHCL']=(lam,0,lr,delay)
if __name__=='__main__':
    if 'train' in sys.argv:
        for seed in exp.seeds:
            for arm in ['FedHCDR','LocalHCDR']:
                exp.one(arm,'noHCL',seed)
    x={}
    result={'fixed_config':key,'seeds':exp.seeds,'runs':{},'effects':{}}
    for arm in ['FedHCDR','LocalHCDR']:
        for tag in [key,'noHCL']:
            label=arm+'-'+tag
            rows=[]
            runs=[]
            for seed in exp.seeds:
                p=exp.pathfor(arm,tag,seed)
                a=np.stack([metrics(np.load(p/'log'/(d+'-ranks.npy')).ravel()) for d in exp.dom])
                rows.append(a)
                runs.append(dict(**exp.stats(p),seed=seed,path=p.name,seconds=json.loads((p/'run.json').read_text())['seconds'],test=summary(a,exp.dom)))
            x[label]=np.asarray(rows)
            result['runs'][label]=dict(runs=runs,avg=summary(x[label].mean(0),exp.dom))
    fed=x['FedHCDR-'+key]-x['FedHCDR-noHCL']
    local=x['LocalHCDR-'+key]-x['LocalHCDR-noHCL']
    for name,delta in [('HCL_fed',fed),('HCL_local',local),('HCL_interaction',fed-local),('federation_noHCL',x['FedHCDR-noHCL']-x['LocalHCDR-noHCL'])]:
        result['effects'][name]=dict(by_seed=delta.mean((1,2)).tolist(),paired=paired(delta),by_domain=summary(delta.mean(0),exp.dom))
        print(name,np.round(paired(delta)[0],4))
    (exp.report/'hcl.json').write_text(json.dumps(result,indent=2))

