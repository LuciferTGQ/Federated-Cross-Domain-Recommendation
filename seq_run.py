"""Fresh isolated copy per method. Train with upstream defaults and its own validation protocol."""
from pathlib import Path
import json,os,shutil,subprocess,sys,time
mbg='--mbg' in sys.argv[1:]
legacy='--fkcb-defaults' in sys.argv[1:]
domains=['Movies','Books','Games'] if mbg else ['Food','Kitchen','Clothing','Beauty']
for name in sys.argv[1:]:
    if name in ('--mbg','--fkcb-defaults'):continue
    m=name.split('-')[0]
    repo={'FairFRL_Fed':'FairFRL','VeriFRL_Fed':'VeriFRL'}.get(m,'FedDCSR')
    src=Path('private')/repo
    dst=Path(('private/mbg-full' if legacy else 'private/mbg-paper') if mbg else 'private/sequence')/name
    if mbg and (dst/'run.json').exists() and json.loads((dst/'run.json').read_text())['exit']==0:
        continue
    resume=mbg and (dst/'src/last.pt').exists()
    if not resume:dst.mkdir(parents=True,exist_ok=False)
    code=dst/'src'
    if not resume:
        shutil.copytree(src,code,ignore=shutil.ignore_patterns('.git','__pycache__','data','checkpoint','log','pic'))
        for d in domains:
            p=code/'data'/d
            shutil.copytree(Path('private/seq')/d,p)
            if repo!='FedDCSR':shutil.copyfile(p/'valid_data.txt',p/'tracin_data.txt')
        if m in ('FedDCSR','FairFRL_Fed','VeriFRL_Fed'):
            from seq_compat import adapt
            adapt(code)
            if name=='FairFRL_Fed-chunk' or (mbg and m=='FedDCSR'):
                from seq_compat import chunk_fair
                chunk_fair(code)
        if m=='FedContrastVAE':
            from seq_compat import adapt_contrast
            adapt_contrast(code)
            if name.endswith('-chunk'):
                from seq_compat import chunk_contrast
                chunk_contrast(code)
        if mbg:
            from mbg_tools import adapt_mbg
            adapt_mbg(code,m)
            if not legacy and m=='FedDCSR':
                # The trainer comment calls Movie/Book/Game BMG. MBG is the corresponding scenario in README.
                tr=code/'trainer.py'
                src_text=tr.read_text(encoding='utf8')
                key='beta = 2.0  # 2.0 for FKCB, 0.5 for BMG and SGH'
                assert src_text.count(key)==1
                tr.write_text(src_text.replace(key,'beta = 0.5  # MBG, per authors scenario comment'),encoding='utf8')
        main=code/'main.py'
        main.write_text(main.read_text(encoding='utf8').replace('torch.autograd.set_detect_anomaly(True)','torch.autograd.set_detect_anomaly(False)'),encoding='utf8')
    args=['-X','utf8','-u','main.py','--method',m,'--seed','42']
    if repo!='FedDCSR':args+=['--disable_influence','--ckpt_interval','0']
    if mbg and not legacy:args+=["--anneal_cap","0.01"]
    args+=domains
    info=dict(args=args,repo=repo,revision=subprocess.check_output(['git','-C',src,'rev-parse','HEAD'],text=True).strip(),start=time.time())
    if resume:
        prior=(dst/'console.log').stat()
        # Sum completed attempts, excluding time off between resumptions.
        record=dst/'run.json'
        info['previous_active_seconds_estimate']=(json.loads(record.read_text())['seconds']
            if record.is_file() else prior.st_mtime-prior.st_ctime)
        info['resumed']=True
    if mbg:info.update(beta=(2.0 if legacy else 0.5) if m=='FedDCSR' else None)
    print('start',name,flush=True)
    with (dst/'console.log').open('ab' if resume else 'wb') as f:
        rc=subprocess.call([sys.executable,*args],cwd=code,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONHASHSEED='42',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4'))
    info.update(seconds=time.time()-info['start']+info.get('previous_active_seconds_estimate',0),exit=rc)
    (dst/'run.json').write_text(json.dumps(info,indent=2))
    print(name,rc,info['seconds'],flush=True)
    if rc:raise SystemExit(rc)
