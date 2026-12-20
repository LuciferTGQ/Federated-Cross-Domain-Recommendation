from pathlib import Path
import sys,os,json
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
sys.path[:0]=[str(Path.cwd()),str(Path.cwd()/'hcdr_study')]
from measure import study,metric,get,rnd,seeds,scenes,info
from item_evidence import train_matrix,source_view,whiten,ItemEvidence
import numpy as np
from scipy.special import softmax
root=Path('private/hcdr-profile')
out=Path('hcdr_profile')
coeff=json.loads(Path('hcdr_study/estimates.json').read_text())
cal=json.loads(Path('hcdr_study/calibration.json').read_text())
def data(scene,d):return Path('private/hcdr-v2'+('-fkcb' if scene=='FKCB' else ''))/'src'/'data'/(d+'_'+scene)
def srcs(scene,d):return [s for s in scenes[scene] if s!=d]
def panel(scene,d,split):return study/scene/'panels'/split/d
def batch(scene,d,split,seed):
    p=panel(scene,d,split)
    q=coeff[scene][d]
    c=cal[scene][str(seed)]['c']
    pop,cos,net=[get(p,k) for k in ['pop','cos',f'net-{seed}']]
    e=np.stack([get(p,'e-'+s) for s in srcs(scene,d)],-1)
    a,b=q['local']
    return pop,cos,net,e,a*pop+b*cos+c*net,e@np.array(q['coeff'],np.float32)
def dump(name,v):(out/name).write_text(json.dumps(v,indent=1,ensure_ascii=False),encoding='utf8')
def save(p,y):np.save(p,np.array(y,dtype=np.float32))
