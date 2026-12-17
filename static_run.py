"""Use same-round heads and frozen FedHCDR candidate sets for repository comparison models."""
from pathlib import Path
import json,time,sys,os,subprocess,shutil,pickle
root=Path('../FedHCDR-Douban/work')
for arg in sys.argv[1:]:
    name,scene=arg.split('-')[:2]
    base=Path('private/static')/arg
    dst=base/'work'
    if dst.exists():raise FileExistsError(dst)
    shutil.copytree(root,dst,ignore=shutil.ignore_patterns('data','pic','__pycache__','log','checkpoint'))
    domains=['Food','Kitchen','Clothing','Beauty'] if scene=='FKCB' else ['Book','Movie','Music']
    for d in domains:
        sub=d+'_'+scene
        src=Path('../FedHCDR复现/work/data' if scene=='FKCB' else '../FedHCDR-Douban/work/data')/sub
        out=dst/'data'/sub
        (out/'prep_data').mkdir(parents=True)
        for f in src.iterdir():
            if f.suffix in ('.txt','.npy'):shutil.copyfile(f,out/f.name)
        if scene=='FKCB' and name=='FedHCDR':
            for part in ('train','valid','test','graph'):
                fname='HL_HF_'+part+'_data.pkl'
                shutil.copyfile(src/'prep_data'/fname,out/'prep_data'/fname)
        elif scene=='FKCB':
            for part in ('train','valid','test'):
                fname=part+'_data.pkl'
                with (src/'prep_data'/('HL_HF_'+fname)).open('rb') as f: rows=pickle.load(f)
                with (out/'prep_data'/(name[3:]+'_'+fname)).open('wb') as f:pickle.dump([list(r[:2]) for r in rows],f)
    args=['-X','utf8','-u','main.py','--load_prep','--method',name,'--seed','42','--num_round','60','--local_epoch','3','--batch_size','1024','--lr','0.001','--model_id','seed42',*domains]
    if name=='FedHCDR' and scene=='FKCB':args+=['--lam','2','--gamma','2']
    cpu=arg.endswith('-cpu')
    if cpu:
        main=dst/'main.py'
        main.write_text(main.read_text(encoding='utf8').replace('default=torch.cuda.is_available()', 'default=False'),encoding='utf8')
    info=dict(args=args,source='bc788e2',device='cpu' if cpu else 'auto',start=time.time())
    with (base/'console.log').open('wb') as f:
        rc=subprocess.call([sys.executable,*args],cwd=dst,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='2',FEDHCDR_RESUME='0',PYTHONHASHSEED='42'))
    info.update(seconds=time.time()-info['start'],exit=rc)
    (base/'run.json').write_text(json.dumps(info,indent=2))
    print(arg,rc,info['seconds'],flush=True)
