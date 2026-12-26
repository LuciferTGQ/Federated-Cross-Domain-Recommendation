"""Isolated static FKCB controls. Run at project root with PYTHONHASHSEED=42.
Use the archived linear-off checkpoint for param-only inference: same low-pass
updates and local KT, teacher was transmitted but no computation consumes it.
"""
import os,sys,time,hashlib,json,subprocess
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
root=Path(__file__).resolve().parent
src=root.parent/'Federated-Cross-Domain-Recommendation'/'private'
sys.path.insert(0,str(root/'work'))
import main,fl
arm=sys.argv[1];seed=int(sys.argv[2]) if len(sys.argv)>2 else 42
assert arm in ('correct','swapped','local','params','cos','cos_swap')
home=root/'private/evidence/static'/str(seed)/arm
home.mkdir(parents=True,exist_ok=True)
domains=['Food','Kitchen','Clothing','Beauty']
reuse=arm=='params' and seed==42
args=['--method','FedHCDR','--seed',str(seed),'--num_round','60','--local_epoch','3','--batch_size','1024',
      '--eval_interval','1','--frac','1','--lr','0.001','--lam','2','--gamma','2',
      '--transfer','local' if arm=='local' else 'fixed','--model_id',f'seed{seed}',
      '--checkpoint_dir',str(home/'weights'),'--log_dir',str(home/'log'),'--load_prep','--validation_only']
if seed==42:args.append('--replay_prep')
sys.argv=['main.py']+args+domains
os.chdir(src)
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
start=time.time()
meta=dict(mode=arm,seed=seed,args=args+domains,inputs=digest(src/'inputs.json'),code=digest(Path(__file__)),
    base=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip())
def save(name,z):
    f=home/(name+'.json')
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(z,indent=1));tmp.replace(f)
def probe(t,ue,neg,g,alt,round,mode):
    def measure(teach):
        x=ue.detach().requires_grad_();y=neg.detach().requires_grad_()
        def score(v):
            if mode=='linear':return t.discri(v,teach)
            return F.cosine_similarity(v,teach,dim=-1,eps=1e-6).unsqueeze(-1)
        a,b=score(x),score(y)
        loss=t.hinge_criterion(a,b)
        grad=torch.autograd.grad(loss.sum(),(x,y))
        return a-b,loss,torch.cat(grad,-1)
    with torch.enable_grad():
        m,l,v=measure(g.detach());n,k,w=measure(alt.detach())
    def rel(x,y):return ((x-y).norm()/x.norm().clamp_min(1e-15)).item()
    return dict(round=round,kind=mode,n=len(ue),teacher_relative=rel(g,alt),raw_margin_mae=(m-n).abs().mean().item(),
          hinge_mae=(l-k).abs().mean().item(),grad_relative=rel(v,w),loss=l.mean().item(),swap_loss=k.mean().item())
def instrument(clients,server,c,i):
    t=c.trainer
    if arm=='local':
        c.set_global_params(server.get_global_params())
    old=t.hi_loss_fn;logged=set()
    def hi(ue,g,ve,nv,neg,r,weights,users,offsets):
        if g is None:return old(ue,g,ve,nv,neg,r,weights,users,offsets)
        if arm=='correct' and r in [2,5,10,20,30] and r not in logged and hasattr(server,'alt'):
            alt=server.alt[i][users]
            for kind in ('linear','cos'):
                row=probe(t,ue,neg,g,alt,r,kind)
                with (home/'probe.jsonl').open('a') as f:f.write(json.dumps(dict(domain=c.domain,**row))+'\n')
            logged.add(r)
        if arm.startswith('cos'):
            mainloss=old(ue,None,ve,nv,neg,r,weights,users,offsets)
            def score(x):return F.cosine_similarity(x,g.detach(),dim=-1,eps=1e-6).unsqueeze(-1)
            if r>t.args.wait_round:mainloss=mainloss+t.args.lam*t.hinge_criterion(score(ue),score(neg)).mean()
            return mainloss
        return old(ue,g,ve,nv,neg,r,weights,users,offsets)
    t.hi_loss_fn=hi
def driver(clients,server,cfg):
    for i,c in enumerate(clients):instrument(clients,server,c,i)
    # All domains have one common FKCB ID space. Preserve the activity pattern.
    size=clients[0].UU_adj.shape[0]
    mask=np.zeros(size,int)
    for i,d in enumerate(domains):
        ids=np.loadtxt(src/'data'/(d+'_FKCB')/'train_data.txt',dtype=int,usecols=0)
        mask[np.unique(ids)]|=1<<i
    shift=np.arange(size)
    for x in np.unique(mask):
        ii=np.flatnonzero(mask==x);shift[ii]=np.roll(ii,1)
    meta.update(users=size,permuted=int((shift!=np.arange(size)).sum()))
    # Persist the most recent recipient-specific placebo so a restart does not
    # silently train on a fresh or missing teacher. The original server.external
    # field is unused in fixed/local mode. Clear it immediately after restore.
    write,restore=fl.write_state,fl.restore
    def stash(r,cs,sv,early,decay,args):
        sv.external=getattr(sv,'alt',None)
        try:write(r,cs,sv,early,decay,args)
        finally:sv.external=None
    def resume(cs,sv,early,decay,args):
        rr=restore(cs,sv,early,decay,args)
        if sv.external is not None:sv.alt=sv.external
        sv.external=None
        if arm in ('swapped','cos_swap') and not hasattr(sv,'alt'):raise RuntimeError("Missing saved placebo teacher")
        return rr
    fl.write_state=stash;fl.restore=resume
    agg=server.aggregate_reps
    def collect(cs,order):
        if arm=='params':return
        agg(cs,order)
        if arm not in ('swapped','correct','cos_swap'):return
        total=server.global_reps[0]
        server.alt=[]
        for c in cs:
            own=c.train_weight*c.get_reps_shared()[0]
            server.alt.append(own+(total-own)[shift])
    server.aggregate_reps=collect
    if arm in ('swapped','cos_swap'):
        server.get_global_reps=lambda i:[server.alt[i]] if hasattr(server,'alt') else [None]
    checkpoint=home/'weights'
    if reuse:
        folder=next((src/'runs').glob('linear-off-42-*'))
        info=json.loads((folder/'run.json').read_text())
        assert info['inputs']==meta['inputs'] and info['status']=='complete'
        meta['archive']=folder.name;checkpoint=folder/'weights'
    else:
        fl.run_fl(clients,server,cfg)
    files=checkpoint/'domain_FKCB'/('FedHCDR_seed'+str(seed))
    res={}
    for i,c in enumerate(clients):
        f=files/f'client{i}.pt'
        c.trainer.model.load_state_dict(torch.load(f,weights_only=True))
        c.trainer.discri.load_state_dict(torch.load(str(f)+'.valid-scorer',weights_only=True))
        old=c.cal_test_score
        for split in ('valid','test'):
            def capture(pred):
                res[split+'_'+c.domain]=np.asarray(pred,'i')
                return old(pred)
            c.cal_test_score=capture
            c.evaluation(split)
    np.savez_compressed(home/'ranks.npz',**res)
    for split in ('valid','test'):
        a=np.stack([res[split+'_'+d] for d in domains])
        meta[split]=[100*float(x.mean()) for x in (1/a,a<=10,(a<=10)/np.log2(1+a))]
    meta.update(seconds=time.time()-start,peakMB=torch.cuda.max_memory_allocated()/1e6)
    print('DONE',arm,meta['valid'],meta['test'],flush=True)
    save('done',meta)
if not (home/'done.json').exists():
    save('start',meta)
    main.run_fl=driver
    main.main()
