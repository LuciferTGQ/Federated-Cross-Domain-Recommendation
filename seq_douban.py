"""Run the upstream SDM'24 implementation on fixed Douban, marketplace or MYbank candidates."""
from pathlib import Path
import os,sys,subprocess,json,shutil,time,numpy as np
from seq_compat import adapt,chunk_fair,adapt_contrast,chunk_contrast
shop='--shop' in sys.argv[1:]
bank="--bank" in sys.argv[1:]
domains=["Loan","Account"] if bank else ['Electronics','Appliances','Computers'] if shop else ['Book','Movie','Music']
root=Path('private/FedDCSR')
def patch(path,before,after):
    s=path.read_text(encoding='utf8')
    if before not in s:raise RuntimeError((path,before))
    path.write_text(s.replace(before,after),encoding='utf8')
def run(label):
    name,_,seed=label.partition('-')
    method={'LocalDCSR':'FedDCSR','ParamsOnly':'FedDCSR'}.get(name,name)
    repo=Path('private/FairFRL') if name=='FairFRL' else root
    if name=='FairFRL':method='FairFRL_Fed'
    base=Path('private/bank-runs' if bank else 'private/shop-runs' if shop else 'private/daily')/label
    base.mkdir(parents=True,exist_ok=False)
    code=base/'src'
    shutil.copytree(repo,code,ignore=shutil.ignore_patterns('data','checkpoint','log','pic','.git','__pycache__'))
    for d in domains:
        source=Path('private/bank-seq' if bank else 'private/shop-seq' if shop else 'private/douban-seq')/d
        shutil.copytree(source,code/'data'/d,ignore=shutil.ignore_patterns('*.json','items.npy'))
        if name=='FairFRL':shutil.copyfile(source/'valid_data.txt',code/'data'/d/'tracin_data.txt')
    if name=='FairFRL':
        adapt(code)
        chunk_fair(code)
        if bank:
            # Upstream unconditionally reads a third client's HR even without Clothing.
            patch(code/'utils/train_utils.py','self.clothing_best_score = logs[clients[2].domain]["HR @10"]','self.clothing_best_score = None')
    elif method=='FedDCSR':
        adapt(code)
        chunk_fair(code)  # Shared VGSAN head memory adaptation only. No FairFRL aggregation.
        if name=='LocalDCSR':
            # Preserve the common initial encoder, skip all exchanges thereafter.
            patch(code/'fl.py','if "Fed" in args.method:\n                    # Restore','if round == 1:\n                    # Restore')
            patch(code/'fl.py','if "Fed" in args.method:', 'if False:')
        if name=='ParamsOnly':
            patch(code/'fl.py','if args.method == "FedDCSR":','if False:')
    elif method.endswith('ContrastVAE'):
        adapt_contrast(code)
        chunk_contrast(code)
    elif method.endswith('SASRec'):
        patch(code/'client.py','    def evaluation(self,','    @torch.no_grad()\n    def evaluation(self,')
    # Bypass the evaluation negative generator. The three upstream models share this interface.
    patch(code/'dataset.py','            prep_sessions = prep_functions[self.model](','''            if self.mode in ("valid","test"):
                panel=np.load(os.path.join(dataset_dir,self.mode+"_neg.npy"))
                return [[ [self.num_items]*(self.max_seq_len-len(s)+1)+s[:-1],s[-1],neg.tolist()]
                        for s,neg in zip(sessions,panel,strict=True)]
            prep_sessions = prep_functions[self.model](''')
    patch(code/'client.py','            pred = pred + predictions','''            pred = pred + predictions
        if mode=="test":
            np.save(self.domain+"-test.npy", np.asarray(pred,dtype=int))''')
    tr=code/'trainer.py'
    tr.write_text(tr.read_text(encoding='utf8').replace('torch.autograd.set_detect_anomaly(True)','torch.autograd.set_detect_anomaly(False)'),encoding='utf8')
    main=code/'main.py'
    main.write_text(main.read_text(encoding='utf8').replace('torch.autograd.set_detect_anomaly(True)','torch.autograd.set_detect_anomaly(False)'),encoding='utf8')
    args=['-X','utf8','-u','main.py','--method',method,'--seed',seed or '42','--epochs','40','--local_epoch','3','--lr','0.001','--batch_size','256',*domains]
    if name=='FairFRL':args+=['--disable_influence','--ckpt_interval','0']
    if os.environ.get("DCSR_COOL")=="1":
        from round_cooling import enable
        enable(code)
    info=dict(label=label,command=args,revision=subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip())
    print(label,time.ctime(),flush=True)
    t=time.time()
    with (base/'console.log').open('wb') as f:
        rc=subprocess.call([sys.executable,*args],cwd=code,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONHASHSEED=seed or '42'))
    info.update(seconds=time.time()-t,exit=rc)
    (base/'run.json').write_text(json.dumps(info,indent=2))
    if rc!=0:raise SystemExit(rc)
    print(label,info['seconds'],flush=True)
if __name__=='__main__':
    for label in sys.argv[1:]:
        if label not in ('--shop','--bank'):run(label)
