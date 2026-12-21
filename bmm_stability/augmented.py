"""Development on 42 followed by three additional splits. Test if adding aligned multi-domain features makes low-pass score useful."""
from neural import *
def augdir(s):return target/str(s)/'augmented'
source_code="""
import torch
import numpy as np
buffer=None
def adjusted(walk):
    global buffer
    if buffer is None:
        buffer=torch.as_tensor(np.load('aligned.npy'),device=walk.device)
    a=walk-walk.mean(0,keepdim=True)
    return (a/a.square().mean().sqrt().clamp_min(1e-8)+buffer)*(.5**.5)
"""
def prep(s):
    root=augdir(s)
    code=root/'src'
    if (code/'input_scale.py').exists():return
    shutil.copytree(folder(s)/'src',code,ignore=shutil.ignore_patterns('__pycache__','log','checkpoint','pic'),dirs_exist_ok=True)
    p=code/'models'/'hl_filter'/'hl_hf_model.py'
    txt=p.read_text(encoding='utf8').replace('user_emb_s = self.user_emb_rw(M)','user_emb_s = self.user_emb_rw(adjusted(M))')
    p.write_text('from input_scale import adjusted\n'+txt,encoding='utf8')
    x=np.hstack([whiten(view(train_matrix(dataset(s,d)),17)) for d in domains])
    # Project the 96 concatenated features isometrically into the existing 128 input dimensions.
    rotation=np.linalg.qr(np.random.default_rng(413).standard_normal((128,96)))[0].T
    z=x@rotation
    np.save(code/'aligned',np.asarray(z/np.sqrt(np.mean(z**2)),dtype=np.float32))
    (code/'input_scale.py').write_text(source_code)
@torch.no_grad()
def dev(s,d):
    root=augdir(s)
    x=train_matrix(dataset(s,d))
    with open(dataset(s,d)/'prep_data'/'HL_HF_graph_data.pkl','rb') as f:
        uu,vv,walk,_=pickle.load(f)
    w=root/'D-original-42'/'weights'/'domain_BMM'/'FedHCDR_seed42'/f'client{domains.index(d)}.pt'
    model=HL_HF(*x.shape,SimpleNamespace(cuda=True,gpu='0',n_rw=128)).cuda()
    model.load_state_dict(torch.load(w,map_location='cpu',weights_only=True)['model'])
    model.eval()
    walk=(adjusted(walk)+torch.from_numpy(np.load(root/'src'/'aligned.npy')))*(.5**.5)
    model.graph_convolution_lo(uu.cuda(),vv.cuda(),walk.cuda())
    model.graph_convolution_hi(uu.cuda(),vv.cuda())
    lo=normalize(model.lo_model.U_s)@normalize(model.lo_model.V_s).T
    hi=normalize(model.hi_model.U_e)@normalize(model.hi_model.V_e).T
    p=dataset(s,d)
    c=tensor(np.column_stack([np.loadtxt(p/'valid_data.txt',dtype=np.int64)[:,1],np.load(p/'valid_neg.npy')]))
    base=inputs(s,d,'valid')[1]
    curve={}
    for k,v in [('lo',lo),('both',lo+hi)]:
        y=v.gather(1,c).cpu().numpy()
        curve[k]=rnd([rates(base+w*y) for w in grid])
    z=normalize(model.lo_model.U_s)
    z=z-z.mean(0)
    gram=z.T@z
    return dict(curves=curve,rank=float(gram.trace().square()/gram.square().sum()),common=float(lo.mean(0).var()/lo.var(dim=1).mean()))
if __name__=='__main__':
    for s in splits:
        root=augdir(s)
        prep(s)
        exp.base=root
        exp.code=root/'src'
        exp.dom=domains
        stats=exp.one('D','original',42,screen=True)
        results={d:dev(s,d) for d in domains}
        avg={k:rnd(np.mean([q['curves'][k] for q in results.values()],0)) for k in ['lo','both']}
        save(f'augmented-{s}',dict(grid=grid,train=train_info(s,root),avg=avg,by_domain=results))
        print(s,stats,max(row[0] for row in avg['both']),flush=True)
