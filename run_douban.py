"""Sequential isolated Douban runs. Use the baseline Python environment."""
import json, os, subprocess, sys, time
from pathlib import Path

root = Path(__file__).resolve().parent
methods = ['smoke','LocalMF','FedMF','FedHCDR','LocalGNN','FedGNN','LocalHCDR']

def run(label, domains=('Book','Movie','Music')):
    scenario = ''.join(d[0] for d in domains)
    smoke = label=='smoke'
    method = 'FedHCDR' if smoke or label=='LocalHCDR' else label
    tag = f'{scenario}-{label}-42-'+time.strftime('%Y%m%d-%H%M%S')
    out = root/'runs'/tag
    out.mkdir(parents=True)
    cmd=[sys.executable,'-u','main.py','--load_prep','--method',method,'--seed','42',
         '--num_round','2' if smoke else '60','--local_epoch','1' if smoke else '3',
         '--batch_size','1024','--eval_interval','1','--frac','1','--lr','0.001',
         '--lam','2','--gamma','2','--model_id','seed42','--checkpoint_dir',str(out/'weights'),
         '--log_dir',str(out/'log'),*domains]
    info=dict(status='running',label=label,start=time.time(),argv=cmd)
    meta=out/'run.json'
    meta.write_text(json.dumps(info,indent=2))
    print(tag,flush=True)
    with (out/'console.log').open('wb') as f:
        ret=subprocess.call(cmd,cwd=root/'work',stdout=f,stderr=subprocess.STDOUT,
            env=dict(os.environ,PYTHONHASHSEED='42',FEDHCDR_RESUME='0',FEDHCDR_WALK='gpu',
                     BMM_SMOKE=str(int(smoke)),BMM_LOCAL_CONTROL=str(int(label=='LocalHCDR')),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4'))
    info.update(status='complete' if ret==0 else 'failed',seconds=time.time()-info['start'],code=ret)
    meta.write_text(json.dumps(info,indent=2))
    print(label,info['status'],round(info['seconds'],2),flush=True)
    if ret: raise SystemExit(ret)

if __name__=='__main__':
    for name in sys.argv[1:] or methods:
        if name not in methods: raise ValueError(name)
        run(name)
