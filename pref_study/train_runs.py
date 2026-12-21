"""Run controlled preference-input experiments on staged data from d6224af."""
import sys,os,shutil,json,subprocess,time,re
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
sys.path.insert(0,str(Path.cwd()))
from item_evidence import source_view,train_matrix,whiten
import numpy as np
out=Path('pref_study')
home=Path('private/preference-study').resolve()
ds={'FKCB':['Food','Kitchen','Clothing','Beauty'],'BMM':['Book','Movie','Music']}
def old(scene,s):
    if scene=='FKCB':return Path('private/hcdr-v2-fkcb').resolve()
    return Path('private/hcdr-v2' if s==42 else f'private/bmm-stability/{s}').resolve()
def modelseed(scene,s):return s if scene=='FKCB' else 42
def checkpoint(scene,s,kind):
    sub=f'D-original-{modelseed(scene,s)}'
    if kind=='D':return old(scene,s)/sub
    if kind=='W' and scene=='BMM':return Path(f'private/bmm-stability/{s}/walk').resolve()/sub
    if kind=='A' and scene=='BMM':return Path(f'private/bmm-stability/{s}/augmented').resolve()/sub
    return home/scene/str(s)/kind
def perm(x,seed):
    rng=np.random.default_rng(seed)
    a=np.lexsort((rng.random(x.shape[0]),np.diff(x.indptr)))
    p=np.empty_like(a)
    for g in np.array_split(a,len(a)//32):
        g=rng.permutation(g)
        p[g]=np.roll(g,1)
    return p
def create(scene,s):
    origin=old(scene,s)/'src'
    folder=home/scene/str(s)/'src'
    if (folder/'done').exists():return folder
    folder.mkdir(parents=True,exist_ok=True)
    shutil.copytree(origin,folder,dirs_exist_ok=True,ignore=shutil.ignore_patterns('log','pic','__pycache__','checkpoint'))
    names=ds[scene]
    xs=[train_matrix(origin/'data'/(d+'_'+scene)) for d in names]
    views=[whiten(source_view(x)) for x in xs]
    rotation=np.linalg.qr(np.random.default_rng(413).standard_normal((128,32*len(names))))[0].T
    shuffled=[v[perm(x,1301+s+31*j)] for j,(v,x) in enumerate(zip(views,xs))]
    for j in range(len(names)):
        for mode in ('A','T','S'):
            blocks=[v if j==k or mode=='A' else (np.zeros_like(v) if mode=='T' else shuffled[k]) for k,v in enumerate(views)]
            z=np.hstack(blocks)@rotation
            np.save(folder/f'{mode}-{j}',np.asarray(z/np.sqrt(np.mean(z**2)),dtype=np.float32))
    p=folder/'client.py'
    text=p.read_text(encoding='utf8')
    anchor='            self.M = M\n'
    assert text.count(anchor)==1
    p.write_text(text.replace(anchor,anchor+'''            mode=os.environ['PREF_MODE']
            if mode=="W":
                a=M-M.mean(0,keepdim=True)
                self.M=a/a.square().mean().sqrt().clamp_min(1e-8)
            if mode in ('A','S','T'):
                z=torch.as_tensor(np.load(f'{mode}-{c_id}.npy'),device=M.device)
                a=M-M.mean(0,keepdim=True)
                self.M=(a/a.square().mean().sqrt().clamp_min(1e-8)+z)*(.5**.5)
'''),encoding='utf8')
    (folder/'done').touch()
    return folder
def stats(path):
    log=(path/'console.log').read_text(encoding='utf8',errors='replace')
    best,score=re.findall(r'Selected round (\d+), validation MRR ([.\d]+)',log)[-1]
    rounds=re.findall(r'Epoch(\d+) Valid:',log)
    return dict(best=int(best),valid=float(score)*100,rounds=int(rounds[-1]),seconds=round(json.loads((path/'run.json').read_text())['seconds'],1))
def run(scene,s,kind):
    path=checkpoint(scene,s,kind)
    if (path/'run.json').exists():
        if json.loads((path/'run.json').read_text())['exit']:raise RuntimeError(path)
        return stats(path)
    assert path.is_relative_to(home)
    path.mkdir(parents=True,exist_ok=True)
    src=create(scene,s)
    seed=modelseed(scene,s)
    oldrun=checkpoint(scene,s,{'H':'A','F':'E'}.get(kind,'D'))
    args=json.loads((oldrun/'run.json').read_text())['args']
    patience={'E':15,'F':60,'H':15}.get(kind,5)
    if kind in ['H','F']:
        i=args.index('--es_patience')
        del args[i:i+2]
    if kind=='F':
        assert scene=='BMM' and s==2026
        args[args.index('--num_round')+1]='43'
    for k,directory in [('--checkpoint_dir','weights'),('--log_dir','log')]:
        args[args.index(k)+1]=str(path/directory)
    args[args.index('--num_round'):args.index('--num_round')]=['--es_patience',str(patience)]
    state=path/'weights'/'round-state.pt'
    if kind in ['E','F','H'] and not state.exists():
        import torch
        shutil.copytree(oldrun/'weights',path/'weights',dirs_exist_ok=True)
        # Keep device annotations of local optimizer and server tensors when rewriting state.
        y=torch.load(state,weights_only=False)
        y['early'].update(patience=patience,checkpoint_path=str(path/'weights'))
        torch.save(y,state)
        saved=y['round']
        del y
        torch.cuda.empty_cache()
        text=(oldrun/'console.log').read_text(encoding='utf8',errors='replace')
        text=text.split('Epoch'+str(saved+1)+' Valid:')[0]
        (path/'console.log').write_text(text+f'\nEXTEND at saved round {saved}\n',encoding='utf8')
    resume=state.exists()
    start=time.time()
    print(time.ctime(),scene,s,kind,'resume',resume,flush=True)
    with (path/'console.log').open('ab') as outlog:
        rc=subprocess.call([sys.executable,*args],cwd=src,stdout=outlog,stderr=subprocess.STDOUT,
          env=dict(os.environ,PYTHONHASHSEED=str(seed),FEDHCDR_RESUME=str(int(resume)),FEDHCDR_WALK='gpu',BMM_SMOKE='0',
                   BMM_ARM='D',PREF_MODE=('A' if kind=='H' else kind),SCREEN='1',BMM_LOCAL_CONTROL='0',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3'))
    (path/'run.json').write_text(json.dumps(dict(args=args,exit=rc,seconds=time.time()-start,seed=seed,kind=kind,patience=patience,resume=resume),indent=2))
    if rc:raise RuntimeError(path)
    return stats(path)
if __name__=='__main__':
    for task in sys.argv[1:]:
        scene,s,k=task.split('-')
        print(task,run(scene,int(s),k),flush=True)
