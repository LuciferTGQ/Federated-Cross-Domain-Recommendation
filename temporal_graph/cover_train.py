"""Amazon time split. Run isolated 64-dimensional, bounded-budget versions of the two VGSAN baselines."""
from pathlib import Path
import os,sys,subprocess,shutil,time,json
sys.path.insert(0,str(Path.cwd()))
from seq_compat import adapt,chunk_fair
domains=['CDs_and_Vinyl','Books','Movies_and_TV']
def edit(file,start,end,body):
    s=file.read_text(encoding='utf8')
    i=s.index(start);j=s.index(end,i)
    file.write_text(s[:i]+body+s[j:],encoding='utf8')
def replace(file,a,b):
    s=file.read_text(encoding='utf8')
    assert a in s,(file,a)
    file.write_text(s.replace(a,b),encoding='utf8')
def prepare(src,code,name,dim):
    shutil.copytree(src,code,ignore=shutil.ignore_patterns('data','checkpoint','log','pic','.git','__pycache__'))
    for d in domains:
        source=Path('private/amazon-expanded')/d
        path=code/'data'/d;path.mkdir(parents=True)
        for f in ('train_data.txt','valid_data.txt','test_data.txt','valid_neg.npy','test_neg.npy','num_items.txt'):
            shutil.copyfile(source/f,path/f)
        if name=='FairFRL':shutil.copyfile(source/'valid_data.txt',path/'tracin_data.txt')
    adapt(code);chunk_fair(code)
    replace(code/'models/vgsan/config.py','hidden_size = 256','hidden_size = '+str(dim))
    replace(code/'dataset.py','            prep_sessions = prep_functions[self.model](','''            if self.mode in ("valid","test"):
                panel=np.load(os.path.join(dataset_dir,self.mode+"_neg.npy"))
                return [[[self.num_items]*(self.max_seq_len-len(s)+1)+s[:-1],s[-1],neg]
                        for s,neg in zip(sessions,panel,strict=True)]
            prep_sessions = prep_functions[self.model](''')
    replace(code/'client.py','            pred = pred + predictions','''            pred = pred + predictions
        if mode=="test":
            np.save(self.domain+"-test.npy", np.asarray(pred,dtype=int))''')
    for file in [code/'main.py',code/'trainer.py']:
        s=file.read_text(encoding='utf8').replace('torch.autograd.set_detect_anomaly(True)','torch.autograd.set_detect_anomaly(False)')
        file.write_text(s,encoding='utf8')
    replace(code/'main.py','import torch\n','import torch\ntorch.backends.cuda.matmul.allow_tf32=True\n')
    g=code/'models/vgsan/gnn.py'
    replace(g,'ctx.save_for_backward(adj)','''if not hasattr(adj,"cached_at"):
            adj.cached_at=adj.transpose(0,1).coalesce()
        ctx.save_for_backward(adj.cached_at)''')
    replace(g,'torch.sparse.mm(a.transpose(0,1),g)','torch.sparse.mm(a,g)')
    tr=code/'trainer.py'
    replace(tr,'split(192)','split(1024)')
    # Vectorize the same evaluation predicate and preserve official strict > handling.
    s=tr.read_text(encoding='utf8')
    i=s.index('        pred = []',s.index('    def test_batch(self, sessions)'))
    j=s.index('        return pred',i)+len('        return pred')
    tr.write_text(s[:i]+'''        scores=result[:,-1,:]
        target=scores.gather(1,ground_truth.reshape(-1,1))
        return (1+(scores.gather(1,neg_list)>target).sum(1)).cpu().tolist()'''+s[j:],encoding='utf8')
    # Bound storage to a single recoverable state in addition to validation-best.
    if name=='FedDCSR':
        shutil.copyfile('mbg_state.py',code/'mbg_state.py')
        replace(code/'fl.py','        for round in range(1, args.epochs + 1):','''        import mbg_state
        start=mbg_state.restore(clients,server,early_stopping,lr_decay)
        for round in range(start, args.epochs + 1):''')
        replace(code/'fl.py','                lr_decay(round, avg_eval_log, clients)','''                lr_decay(round, avg_eval_log, clients)
                mbg_state.save(round,clients,server,early_stopping,lr_decay)''')
    else:
        # Same normalized similarity, without three 512x512x64 expanded tensors.
        edit(code/'losses.py','        sim11 = self.cossim','        d = sim12.shape','''        u=F.normalize(batch_sample_one,dim=-1,eps=1e-8)
        v=F.normalize(batch_sample_two,dim=-1,eps=1e-8)
        sim11=(u@u.T)/self.temperature
        sim22=(v@v.T)/self.temperature
        sim12=(u@v.T)/self.temperature
''')
        replace(g,'adj.cached_at=adj.transpose(0,1).coalesce()','''adj.cached_at=adj.transpose(0,1).coalesce().to_sparse_csr()
            adj.cached_a=adj.coalesce().to_sparse_csr()''')
        replace(g,'return torch.sparse.mm(adj,h)','return torch.sparse.mm(adj.cached_a,h)')
        # Save server feedback and rollback state alongside the normal MBG snapshot.
        file=code/'mbg_state.py'
        shutil.copyfile('mbg_state.py',file)
        replace(file,'server,early,decay):','server,early,decay,rollback):')
        replace(file,'dict(round=r,records=','dict(round=r,weights=[c.train_weight for c in clients],rollback=vars(rollback),attr=dict(server.attributor.scores),records=')
        replace(file,"    return z['round']+1","""    for c,weight in zip(clients,z['weights']): c.train_weight=weight
    vars(rollback).update(z['rollback'])
    server.attributor.scores.update(z['attr'])
    return z['round']+1""")
        replace(code/'fl.py','        for round in range(1, args.epochs + 1):','''        import mbg_state
        start=mbg_state.restore(clients,server,early_stopping,lr_decay,return_best)
        for round in range(start, args.epochs + 1):''')
        replace(code/'fl.py','        args.do_eval = True','''                mbg_state.save(round,clients,server,early_stopping,lr_decay,return_best)
        args.do_eval = True''')
        shutil.copyfile('round_cooling.py',code/'round_cooling.py')
        replace(code/'client.py','            for _, sessions in self.train_dataloader:','''            import round_cooling
            for _, sessions in self.train_dataloader:
                round_cooling.cool()''')
def run(spec):
    name,r=spec.split(':');dim=64
    home=Path('private/coverage')/name/r;src=Path('private')/name
    code=home/'src';rec=home/'run.json'
    if rec.exists() and json.loads(rec.read_text()).get('exit')==0:return
    if not code.exists():prepare(src,code,name,dim)
    method=name if name=='FedDCSR' else 'FairFRL_Fed'
    args=['-X','utf8','-u','main.py','--method',method,'--seed',r,'--epochs','12','--local_epoch','1','--lr','0.001','--batch_size','512','--es_patience','4','--max_seq_len','32',*domains]
    if name=='FairFRL':args.extend(['--disable_influence','--ckpt_interval','0'])
    info=dict(args=args,dim=dim,start=time.time(),revision=subprocess.check_output(['git','-C',src,'rev-parse','HEAD'],text=True).strip())
    rec.write_text(json.dumps(info,indent=1))
    with (home/'console.log').open('ab') as log:
        rc=subprocess.call([sys.executable,*args],cwd=code,stdout=log,stderr=subprocess.STDOUT,
          env=dict(os.environ,OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',PYTHONHASHSEED=r))
    info.update(exit=rc,seconds=time.time()-info['start'])
    rec.write_text(json.dumps(info,indent=1))
    print(spec,rc,info['seconds'],flush=True)
    if rc:raise SystemExit(rc)
if __name__=='__main__':
    for spec in sys.argv[1:]:run(spec)
