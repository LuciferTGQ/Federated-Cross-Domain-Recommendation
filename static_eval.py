"""CPU-only checkpoint evaluation, without replacing upstream logs or checkpoints."""
from pathlib import Path
import json,sys,subprocess,os,time
bootstrap="""
import runpy,torch,functools,sys
torch.cuda.is_available=lambda:False
torch.load=functools.partial(torch.load,map_location='cpu')
sys.argv[0]='main.py'
runpy.run_path('main.py',run_name='__main__')
"""
for tag in sys.argv[1:]:
    root=Path('private/static')/tag
    record=json.loads((root/'run.json').read_text())
    args=record['args'][4:]+['--do_eval','--log_dir','cpu_eval_log']
    env=dict(os.environ,PYTHONHASHSEED='42',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3')
    start=time.time()
    with (root/'cpu_eval.log').open('xb') as f:
        rc=subprocess.call([sys.executable,'-X','utf8','-u','-c',bootstrap,*args],env=env,cwd=root/'work',stdout=f,stderr=subprocess.STDOUT)
    (root/'cpu_eval.json').write_text(json.dumps({'args':args,'seconds':time.time()-start,'exit':rc},indent=2))
    print(tag,rc,flush=True)
