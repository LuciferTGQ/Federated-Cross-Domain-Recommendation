"""Second Douban seed with fixed graph/cache and the existing validation policy."""
import os,sys,subprocess,time,json
from pathlib import Path
root=Path('../FedHCDR-Douban').resolve()
out=Path('private/bmm2026').resolve()
out.mkdir(exist_ok=False)
cmd=[sys.executable,'-u','main.py','--load_prep','--method','FedHCDR','--seed','2026',
     '--num_round','60','--local_epoch','3','--batch_size','1024','--eval_interval','1',
     '--frac','1','--lr','0.001','--lam','2','--gamma','2','--model_id','seed2026',
     '--checkpoint_dir',str(out/'weights'),'--log_dir',str(out/'log'),'Book','Movie','Music']
start=time.time()
with (out/'console.log').open('wb') as f:
    rc=subprocess.call(cmd,cwd=root/'work',env=dict(os.environ,PYTHONHASHSEED='2026',BMM_LOCAL_CONTROL='0',
         BMM_SMOKE='0',FEDHCDR_RESUME='0',FEDHCDR_WALK='gpu',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4'),stdout=f,stderr=subprocess.STDOUT)
(out/'run.json').write_text(json.dumps(dict(seconds=time.time()-start,argv=cmd,exit=rc)))
sys.exit(rc)
