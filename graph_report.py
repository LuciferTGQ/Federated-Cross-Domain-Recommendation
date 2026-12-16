"""Use frozen runs after validation. Only primary, validation-selected and DP controls enter test."""
import json
from pathlib import Path
import torch
import numpy as np
from graph_target import measure
from study_data import candidates,metrics

torch.set_num_threads(3)
output=Path('study/graph')
output.mkdir(exist_ok=True,parents=True)
for f in sorted(Path('private/graph').glob('*/validation.json')):
    report=json.loads(f.read_text())
    cfg=report['config']
    name=cfg['name']
    report['test']={}
    if name.endswith(('-paper','-s2','-dp')) or name=='cloth-code':
        cand=torch.as_tensor(candidates(cfg['scene'],cfg['target'],'test'),dtype=torch.long)
        for method in ('source','single'):
            state=torch.load(f.parent/(method+'.pt'),map_location='cpu',weights_only=True)
            ranks=measure(state,cand,'mf')
            np.save(f.parent/(method+'-test.npy'),ranks)
            report['test'][method]=metrics(ranks)
        print(name,*[np.round(v[:3],3) for v in report['test'].values()])
    with (output/(name+'.json')).open('x') as out:
        json.dump(report,out,indent=2)
