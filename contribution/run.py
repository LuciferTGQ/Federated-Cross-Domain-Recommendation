"""Independent work copies. No updates to the frozen FedHCDR or Douban worktrees."""
from pathlib import Path
import subprocess,os,sys,json,time,shutil
source=Path('../FedHCDR-Douban/work')
def run(job):
    scene,arm,*extra=job.split('-')
    seed=extra[0] if extra else '42'
    assert arm in ['size','uniform','fair','scaled'] and scene in ('BMM','FKCB')
    domains=['Book','Movie','Music'] if scene=='BMM' else ['Food','Kitchen','Clothing','Beauty']
    work=Path('private/agg')/job
    dst=work/'work'
    shutil.copytree(source,dst,ignore=shutil.ignore_patterns('log','checkpoint','data','__pycache__','pic'))
    for d in domains:
        rel=Path('data')/(d+'_'+scene)
        folder=(source if scene=='BMM' else Path('../FedHCDR复现/work'))/rel
        (dst/rel/'prep_data').mkdir(parents=True)
        for f in list(folder.glob('*.txt'))+list(folder.glob('*.npy'))+list(folder.glob('prep_data/HL_HF*.pkl')):
            shutil.copyfile(f,dst/rel/f.relative_to(folder))
    shutil.copyfile('contribution/probe.py',dst/'probe.py')
    fl=dst/'fl.py'
    s='import probe\n'+fl.read_text(encoding='utf8')
    s=s.replace('    n_clients = len(clients)','    n_clients = len(clients)\n    probe.prepare(clients)')
    s=s.replace('                # Train one client','                probe.before(clients[c_id])')
    s=s.replace('            if federated:\n                server.aggregate_params','                probe.after(clients[c_id])\n            probe.update(clients,round)\n            if federated:\n                server.aggregate_params')
    assert s.count('probe.')==4
    fl.write_text(s,encoding='utf8')
    args=['-X','utf8','-u','main.py','--load_prep','--method','FedHCDR','--seed',seed,'--num_round','60','--local_epoch','3','--batch_size','1024','--lr','0.001','--lam','2','--gamma','2','--model_id','seed'+seed,*domains]
    start=time.time()
    print(job,flush=True)
    with (work/'console.log').open('wb') as f:
        rc=subprocess.call([sys.executable,*args],cwd=dst,stdout=f,stderr=subprocess.STDOUT,
            env=dict(os.environ,AGG_ARM=arm,PYTHONHASHSEED=seed,OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',FEDHCDR_RESUME='0',BMM_LOCAL_CONTROL='0',BMM_SMOKE='0'))
    (work/'run.json').write_text(json.dumps(dict(job=job,domains=domains,source='bc788e2',args=args,seconds=time.time()-start,exit=rc),indent=2))
    if rc:raise SystemExit(rc)
if __name__=='__main__':
    for arg in sys.argv[1:]:run(arg)
