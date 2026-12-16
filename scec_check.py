"""Re-use the prior frozen SCEC seed42 result and evaluate the second trained seed."""
import json,shutil
from pathlib import Path
from threadpoolctl import threadpool_limits
import torch
from likelihood_experiment import run
old=Path('../Federated-Cross-Domain-Recommendation')
previous,=(old/'stage4/confirm').glob('SCEC-matched-fixed-42-*')
new,=(old/'private/stage4/runs').glob('SCEC-matched-fixed-2026-*')
torch.set_num_threads(3)
with threadpool_limits(3):
    for split in ['valid','test']:
        dest=Path('stage4/confirm')/new.name/(split+'.json')
        if not dest.exists():
            run(new,'SCEC',split,False,old/'private/SCEC/data')
        for source in [previous/(split+'.json'),dest]:
            obj=json.loads(source.read_text(encoding='utf8'))
            report={k:obj[k] for k in ('run','seed','inputs','weights','avg','domains','selected_round')}
            (Path('study')/f"scec-{obj['seed']}-{split}.json").write_text(json.dumps(report,indent=2))
            print(split,obj['seed'],[[round(obj['avg'][m][g][0],3) for m in ('neural','blend','smooth','smooth_null')] for g in ('all','novel')],flush=True)
