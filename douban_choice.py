"""Controlled static Douban selection. No rerolling of data or test-based model selection."""
import json,os,shutil,subprocess,sys,time,re
from pathlib import Path
import numpy as np
old=Path('../FedHCDR-Douban').resolve()
base=Path('private/bmm-choice').resolve()
code=base/'src'
report=Path('selection')
cfg={'original':(2,2,.001,0),'weakKT':(.5,2,.001,0),'weakCL':(2,.5,.001,0),
     'lowerLR':(2,2,.0005,0),'delay':(2,2,.001,3)}
seeds=[42,2026,2027]
dom=['Book','Movie','Music']
def prepare():
    report.mkdir(exist_ok=True)
    if code.exists():return
    shutil.copytree(old/'work',code,ignore=shutil.ignore_patterns('checkpoint','log','__pycache__','data','pic'))
    for d in dom:
        folder=Path('data')/(d+'_BMM')
        shutil.copytree(old/'work'/folder,code/folder)
    path=code/'fl.py'
    s=path.read_text(encoding='utf8')
    before='clients[c_id].set_global_reps(server.get_global_reps())'
    assert s.count(before)==1
    s=s.replace(before,'''arm=os.getenv("BMM_ARM")
                        if arm!="Params":
                            rep=server.get_global_reps()
                            if arm=="Shuffle" and rep[0] is not None:
                                import numpy as np
                                order=np.random.default_rng(75000+args.seed).permutation(clients[c_id].num_users)
                                teacher=rep[0].clone()
                                teacher[:len(order)]=teacher[order]
                                rep=[teacher]
                            clients[c_id].set_global_reps(rep)''')
    # Params never receives a teacher. Preserve the local shared-specific loss.
    s=s.replace('                    server.aggregate_reps(clients, random_cids)','                    if os.getenv("BMM_ARM")!="Params":server.aggregate_reps(clients, random_cids)')
    assert s.endswith('        load_and_eval_model(n_clients, clients, args)\n')
    s=s.rstrip().rsplit('        load_and_eval_model(n_clients, clients, args)',1)[0]+'        if os.getenv("SCREEN")!="1":load_and_eval_model(n_clients, clients, args)\n'
    path.write_text(s,encoding='utf8')
    from round_cooling import enable
    enable(code)
def oldpath(arm):return next((old/'runs').glob('BMM-'+arm+'-42-*'))
def stats(path):
    txt=(path/'console.log').read_text(encoding='utf8',errors='replace')
    best,v=re.findall(r'Selected round (\d+), validation MRR ([.\d]+)',txt)[-1]
    return dict(best=int(best),valid=float(v)*100,rounds=len(re.findall(r'Epoch\d+ Valid:',txt)))
def pathfor(arm,setting,seed):
    if base.name=='bmm-choice' and seed==42 and setting=='original' and arm in ('FedHCDR','LocalHCDR','LocalGNN','FedGNN'):
        return oldpath(arm)
    return base/(arm+'-'+setting+'-'+str(seed))
def one(arm,setting,seed,screen=False):
    path=pathfor(arm,setting,seed)
    if path.parent!=base:return stats(path)
    lam,gamma,lr,wait=cfg[setting]
    method=arm if arm.endswith(('GNN','MF')) else 'FedHCDR'
    args=['-X','utf8','-u','main.py','--load_prep','--method',method,'--seed',str(seed),'--num_round','60','--local_epoch','3','--batch_size','1024','--eval_interval','1','--frac','1','--lr',str(lr),'--lam',str(lam),'--gamma',str(gamma),'--wait_round',str(wait),'--model_id','seed'+str(seed),'--checkpoint_dir',str(path/'weights'),'--log_dir',str(path/'log'),*dom]
    exists=(path/'run.json').is_file()
    if exists:
        hist=json.loads((path/'run.json').read_text())
        if hist['exit']:raise RuntimeError(str(path))
        if screen or not hist['screen'] or (path/'evaluation.json').exists():return stats(path)
        args+=['--do_eval']
    state=path/'weights'/'round-state.pt'
    resume=not exists and state.is_file()
    previous=0
    if resume:
        # Input is a trusted local run in the selected worktree. Retain pre-interruption artifacts.
        backup=path/('interruption-'+time.strftime('%Y%m%d-%H%M%S'))
        backup.mkdir()
        shutil.copy2(path/'console.log',backup/'console.log')
        shutil.copy2(state,backup/state.name)
        previous=(path/'console.log').stat().st_mtime-(path/'console.log').stat().st_ctime
    elif not exists:path.mkdir(parents=True,exist_ok=False)
    tag='evaluation' if exists else 'console'
    print(time.ctime(),path.name,tag,flush=True)
    start=time.time()
    with (path/(tag+'.log')).open('ab' if resume else 'wb') as out:
        rc=subprocess.call([sys.executable,*args],cwd=code,stdout=out,stderr=subprocess.STDOUT,
          env=dict(os.environ,PYTHONHASHSEED=str(seed),FEDHCDR_RESUME=str(int(resume)),FEDHCDR_WALK='gpu',BMM_SMOKE='0',
                   BMM_ARM=arm,SCREEN=str(int(screen)),BMM_LOCAL_CONTROL=str(int(arm=='LocalHCDR')),OMP_NUM_THREADS='3',MKL_NUM_THREADS='3'))
    rec=dict(args=args,exit=rc,screen=screen,seconds=time.time()-start+previous,resumed=resume,prior_seconds_estimate=previous,arm=arm,seed=seed,setting=setting)
    (path/('evaluation.json' if exists else 'run.json')).write_text(json.dumps(rec,indent=2))
    if rc:raise RuntimeError(str(path))
    return stats(path)
if __name__=='__main__':
    prepare()
    screen={k:one('FedHCDR',k,42,True) for k in cfg}
    best=max(cfg,key=lambda k:screen[k]['valid'])
    print('chosen by validation',best,screen,flush=True)
    (report/'screen.json').write_text(json.dumps(dict(config=cfg,selection=screen,chosen=best,seeds=seeds),indent=2))
    for seed in seeds:
        for arm in ['FedHCDR','LocalHCDR','Params','Shuffle']:
            one(arm,best,seed)
        for arm in ['FedHCDR','LocalHCDR','LocalGNN','FedGNN']:
            one(arm,'original',seed)
