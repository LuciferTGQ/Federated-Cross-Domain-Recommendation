"""Extract validation history and final scores from local logs. Never export user rows."""
import re,json,sys
from pathlib import Path
from datetime import datetime
out={}
for family,targets in [('sequence',['FedSASRec','FedContrastVAE','FedContrastVAE-chunk','FedDCSR-sparse','FairFRL_Fed','FairFRL_Fed-chunk']),('static',['FedPPDM-FKCB','FedP2FCDR-FKCB','FedP2FCDR-FKCB-cpu','FedHCDR-FKCB','FedHCDR-FKCB-cpu'])]:
    for name in targets:
        root=Path('private')/family/name
        src=root/('src' if family=='sequence' else 'work')
        paths=list(src.glob('log/domain_FKCB/*.log'))
        if not paths:continue
        path,=paths
        lines=path.read_text(encoding='utf8',errors='replace').splitlines()
        def clock(line):return datetime.strptime(line[:19],'%Y-%m-%d %H:%M:%S')
        cfg={}
        for line in lines:
            m=re.fullmatch(r'\s*(\w+) : (.+)',line)
            if m and m[1] not in {'checkpoint_dir','log_dir','data_dir','model_dir'}:cfg[m[1]]=m[2]
        for testlog in src.glob('cpu_eval_log/domain_FKCB/*.log'):
            lines.extend(testlog.read_text(encoding='utf8').splitlines())
        history=[]
        saved=[]
        entry=dict(config=cfg,validation=history,saved=saved,scale='fraction',columns=['MRR','HR10','NDCG10'])
        for i,line in enumerate(lines):
            match=re.search(r'\| Epoch\s*(\d+) Valid(?:ation)?:',line)
            if 'Validation score increased.' in line and history:saved.append(history[-1]['round'])
            if not match and not re.search(r'\| (?:Epoch \d+ )?Test:',line):continue
            vals=[float(lines[i+j].strip().split()[-1]) for j in range(1,4)]
            scores={'average':vals,'domains':{}}
            for row in lines[i+4:i+16]:
                sub=re.search(r'\| (Food|Kitchen|Clothing|Beauty):? MRR: ([\d.]+)\s+HR @10: ([\d.]+)\s+NDCG @10: ([\d.]+)',row)
                if sub:scores['domains'][sub[1]]=list(map(float,sub.groups()[1:]))
            if match:
                history.append(dict(round=int(match[1]),elapsed_wall_s=int((clock(line)-clock(lines[0])).total_seconds()),**scores))
            else:entry['test']=scores
        entry['state']='test_complete' if 'test' in entry else 'interrupted' if name in ('FairFRL_Fed','FedContrastVAE','FedP2FCDR-FKCB','FedHCDR-FKCB-cpu') else 'partial'
        if (root/'run.json').exists():
            run=json.loads((root/'run.json').read_text())
            entry['run']={k:v for k,v in run.items() if k in ('args','source','revision','seconds','exit')}
        if (root/'cpu_eval.json').exists():entry['eval_only']=json.loads((root/'cpu_eval.json').read_text())
        out[name]=entry
        print(name,entry['state'],cfg.get('cuda'),len(history),saved[-1:],entry.get('test',{}).get('average'))
Path('comparison/training.json').write_text(json.dumps(out,indent=2),encoding='utf8')
