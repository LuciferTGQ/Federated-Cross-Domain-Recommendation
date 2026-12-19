"""Two-scene confirmations. Shared seed-42 originals and all previously completed runs are reused."""
import json,sys,subprocess,time
from pathlib import Path

def call(script,*args):
    subprocess.run([sys.executable,'-X','utf8','-u','hcdr_mix/'+script+'.py',*args],check=True)
def confirm(scene,mode,seed):
    root=Path('private/hcdr-v2'+('-fkcb' if scene=='FKCB' else ''))
    tag=mode+'-'+str(seed)
    path=root/(mode+'-original-'+str(seed))
    if not (path/'run.json').exists():
        call('run',*(['--fkcb'] if scene=='FKCB' else []),tag)
    if json.loads((path/'run.json').read_text())['exit']!=0:raise RuntimeError(tag)
    results=root/('masked-'+tag+'-'+str(seed))
    plan=results/'calibration.json'
    t=time.time()
    if not plan.exists() or 'by_mode' not in json.loads(plan.read_text()):
        call('masked',scene,str(seed),tag,'valid')
    if not (results/'test-joint_shuffled.npy').exists():
        call('masked',scene,str(seed),tag,'test')
        (results/'elapsed.json').write_text(json.dumps({'seconds':time.time()-t}))
    print('Done',scene,tag,time.ctime(),flush=True)
if __name__=='__main__':
    for task in sys.argv[1:]:
        scene,mode,k=task.split('-')
        confirm(scene,mode,int(k))
