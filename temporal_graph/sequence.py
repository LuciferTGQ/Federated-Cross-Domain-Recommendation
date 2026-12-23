"""Local and FedAvg temporal controls. Run from the repository root."""
import json,copy,time,sys,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32=True
shop=os.environ.get('SEQ_CORPUS','douban')=='shop'
root=Path('private/shop-seq' if shop else 'private/douban-seq')
out=Path('private/temporal_graph')
if shop:out=out/'shop'
dom=['Electronics','Appliances','Computers'] if shop else ['Book','Movie','Music']
def records(d,part):
    return [list(map(int,l.split())) for l in (root/d/(part+'_data.txt')).read_text().splitlines()]
def data(d):
    p=root/d
    n=int((p/'num_items.txt').read_text())
    sets={}
    for part in ['train','valid','test']:
        rows=records(d,part)
        x=pad_sequence([torch.tensor(r[1:-1]) for r in rows],batch_first=True,padding_value=n)
        y=pad_sequence([torch.tensor(r[2:]) for r in rows],batch_first=True,padding_value=-1)
        cand=torch.empty(len(rows),0,dtype=torch.long)
        if part!='train':
            cand=torch.from_numpy(np.column_stack(([r[-1] for r in rows],np.load(p/(part+'_neg.npy'))))).long()
        sets[part]=tuple(v.cuda() for v in (x,y,cand))
    return n,sets

amazon=os.environ.get('SEQ_CORPUS') in ('amazon','amazon3')
if amazon:
    out=out/os.environ['SEQ_CORPUS']
    root=Path('private/amazon-chronological')
    dom=['CDs_and_Vinyl','Books']
    if out.name=='amazon3':dom.append('Movies_and_TV')

class Model(nn.Module):
    def __init__(self,n,pool=False):
        super().__init__()
        self.emb=nn.Embedding(n+1,64,padding_idx=n)
        self.gru=nn.GRU(64,64,batch_first=True)
        self.head=nn.Linear(64,n)
        self.pool=pool
    def features(self,x):
        z=F.dropout(self.emb(x),0.2,self.training)
        if self.pool:
            return z.cumsum(1)/torch.arange(1,z.shape[1]+1,device=z.device)[None,:,None]
        return self.gru(z)[0]
    def forward(self,x,y):
        z=self.features(x)
        mask=y.ge(0)
        return F.cross_entropy(self.head(z[mask]),y[mask])

def stats(s):
    r=1+(s[:,1:]>s[:,:1]).sum(1)
    return np.array([np.mean(1/r),np.mean(r<=10),np.mean((r<=10)/np.log2(1+r))])*100
@torch.no_grad()
def assess(m,ds,reverse=False):
    m.eval()
    x,y,c=ds
    lens=y.ge(0).sum(1)
    if reverse:
        ids=torch.arange(x.shape[1],device=x.device)[None,:]
        x=x.gather(1,torch.where(ids<lens[:,None],lens[:,None]-1-ids,ids))
    z=m.features(x)[torch.arange(len(x)),lens-1]
    return m.head(z).gather(1,c).cpu().numpy()

def exchange(ms,weights,names=('gru.',)):
    with torch.no_grad():
        params=[dict(m.named_parameters()) for m in ms]
        for k in params[0]:
            if not k.startswith(names):continue
            w=sum(p[k]*a for p,a in zip(params,weights))
            for p in params:p[k].copy_(w)

def run(kind,seed,allsets):
    start=time.time()
    p=out/(kind+str(seed))
    if (p/'done.json').exists():return
    p.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    ms=[Model(n,kind=='pool').cuda() for n,_ in allsets]
    for m in ms[1:]:m.gru.load_state_dict(ms[0].gru.state_dict())
    opts=[torch.optim.Adam(m.parameters(),lr=.001) for m in ms]
    w=np.array([len(s['train'][0]) for n,s in allsets],float)
    history=[]
    best=-1
    for rnd in range(1,41):
        for j,(m,opt,(_,ds)) in enumerate(zip(ms,opts,allsets)):
            m.train()
            x,y,_=ds['train']
            for epoch in range(3):
                for ix in torch.randperm(len(x),device='cuda').split(256):
                    opt.zero_grad(set_to_none=True)
                    loss=m(x[ix],y[ix])
                    loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(),5.)
                    opt.step()
        if kind=='fed':exchange(ms,w/w.sum())
        vals=[stats(assess(m,ds['valid'])) for m,(_,ds) in zip(ms,allsets)]
        val=float(np.mean(vals,0)[0])
        history.append(np.array(vals).tolist())
        print(kind,seed,rnd,'valid',round(val,4),round(time.time()-start,1),flush=True)
        if val>best:
            best=val
            at=rnd
            torch.save([m.state_dict() for m in ms],p/'best.pt')
        elif rnd-at>=5:break
    res=dict(method=kind,seed=seed,best=at,valid=history)
    for m,sd in zip(ms,torch.load(p/'best.pt',weights_only=True)):m.load_state_dict(sd)
    for part in ['valid','test','reverse']:
        logits=[assess(m,ds['test' if part=='reverse' else part],part=='reverse') for m,(_,ds) in zip(ms,allsets)]
        np.savez(p/(part+'.npz'),**dict(zip(dom,logits)))
        vals=np.array([stats(s) for s in logits])
        res[part]=vals.tolist()
        print(kind,seed,part,vals.mean(0),flush=True)
    res.update(seconds=time.time()-start,peakMB=torch.cuda.max_memory_allocated()/1e6)
    (p/'done.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':
    sets=[data(d) for d in dom]
    for key in sys.argv[1:]:
        method,seed=key.split(':')
        run(method,int(seed),sets)
