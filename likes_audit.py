"""Check aggregate eligibility of ESWC 2015 Likes. Shared numeric codes alone do not prove shared identity."""
import json,hashlib,subprocess,collections
from pathlib import Path
import numpy as np
base=Path('private/likes')
base.mkdir(parents=True,exist_ok=True)
rev='bdfc9fa4c60312734efba2cbdf3695e6c38b0a49'
report={'commit':rev,'domains':{}}
users=[]
for domain in ['book','movies','music']:
    rows=[]
    files={}
    for tag in ['trainingset','testset']:
        f=base/f'{domain}-{tag}.tsv'
        if not f.exists():subprocess.run(['curl.exe','-fsSL','--max-time','600','--retry','2','-o',str(f),f'https://raw.githubusercontent.com/sisinflab/LinkedDatasets/{rev}/facebook_{domain}/{tag}.tsv'],check=True)
        files[tag]=hashlib.sha256(f.read_bytes()).hexdigest()
        rows.append(np.loadtxt(f,dtype=np.float64))
    a=np.vstack(rows)
    keys,counts=np.unique(a[:,0],return_counts=True)
    users.append(dict(zip(keys,counts)))
    report['domains'][domain]=dict(files=files,rows=len(a),users=len(keys),items=len(np.unique(a[:,1])),values=len(np.unique(a[:,2])))
    print(domain,len(a),len(keys),len(np.unique(a[:,1])),np.percentile(counts,[0,50,100]))
overlap=set.intersection(*[set(u) for u in users])
report['nominal_intersection']={k:sum(all(int(t[u])>=k for t in users) for u in overlap) for k in (1,5,10)}
print(report['nominal_intersection'])
Path('selection/likes.json').write_text(json.dumps(report,indent=2))

