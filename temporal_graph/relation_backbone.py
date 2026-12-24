"""Run the chronological sequence scorer on the expanded catalog, all training transitions."""
import os,sys,time,gc,json
from pathlib import Path
from types import SimpleNamespace,MethodType
import numpy as np
import scipy.sparse as sp
from seq_pair import PairSeq,setup,aggregate,sync,evaluate,stats
from hcdr_seq import GraphConvolution
import torch
import torch.nn.functional as F
sys.path.insert(0,'.')
import round_cooling
from wide_train import frame,graph_layer,cache,names
import wide_panels as wp
torch.set_num_threads(2)
out=Path('private/relations');out.mkdir(exist_ok=True)
pub=Path('temporal_graph/relations');pub.mkdir(exist_ok=True)
def gpu(x):return torch.as_tensor(x,device='cuda')
def get_lookup(path):
    if not path.with_suffix('.npz').exists():
        a=sp.load_npz(cache/path.name/'g.npz').tocsr()
        ids=np.zeros((a.shape[0]+1,128),'i');weight=np.zeros(ids.shape,'f')
        for k,(l,r) in enumerate(zip(a.indptr[:-1],a.indptr[1:])):
            x=a.data[l:r]
            if not len(x):continue
            z=np.argsort(-x,kind='stable')[:128] if len(x)>128 else np.arange(len(x))
            ids[k,:len(z)]=a.indices[l:r][z];weight[k,:len(z)]=x[z]
        np.savez(path.with_suffix('.npz'),ids=ids,weight=weight)
    with np.load(path.with_suffix('.npz')) as data:return gpu(data['ids']),gpu(data['weight'])
def prepare_large(d):
    p3=cache/(d+'3')
    q=np.load(p3/'queries.npz')
    ids=gpu(q['uid']).long()
    n=len(q['count'])
    s={};indices={}
    for part,j in [('valid',3),('test',4)]:
        z=np.load(cache/(d+str(j))/'queries.npz')
        x=gpu(z['x']).long();s[part]=(x,(x<n).long()-1,gpu(z['c']).long())
        indices[part]=gpu(z['ix']).long()
    rows=wp.records(d,'train')
    ts=json.loads((wp.root/d/'train_days.json').read_text())
    assert np.array_equal(q['uid'],[r[0] for r in rows])
    x=np.full((len(rows),31),n,'i');y=np.full_like(x,-1);days=y.copy()
    for i,(r,t) in enumerate(zip(rows,ts)):
        a=len(t)-1
        x[i,:a]=r[1:-1];y[i,:a]=r[2:];days[i,:a]=t[1:]
    s['train']=(gpu(x).long(),gpu(y).long(),None)
    groups=[]
    for left,right in zip(wp.cuts,wp.cuts[1:4]):
        mask=(days>=left)&(days<right)
        groups.append((gpu(np.flatnonzero(mask.any(1))),gpu(np.where(mask,y,-1)).long()))
    assert sum(int((a>=0).sum()) for _,a in groups)==int((y>=0).sum())
    lookup=[None];frames=[None]
    for j in (1,2,3):
        lookup.append(get_lookup(out/(d+str(j))))
        h=sp.load_npz(cache/(d+str(j))/'h.npz')
        frames.append(frame(h,j))
    print(d,len(ids),n,int((y>=0).sum()),flush=True)
    return SimpleNamespace(domain=d,n=n,s=s,gids=ids,groups=groups,indices=indices,frames=frames,lookup=lookup)
def prepare(big):
    torch.manual_seed(17)
    if big:
        return [prepare_large(d) for d in names],len((wp.root/'uids').read_bytes().splitlines())
    bs,n=setup()
    for b,d in zip(bs,['Book','Movie','Music']):b.domain=d
    return bs,n
def make(b,mode,big):
    m=PairSeq(b,'recent')
    m.drop_pair=mode=='stream'
    if big:
        for layer in m.enc.modules():
            if isinstance(layer,GraphConvolution):layer.forward=MethodType(graph_layer,layer)
    return m.cuda()
def queries(m,x,row,pos,j,z):
    h=z[row,pos];q=[h];r=[m.out.weight]
    if j and not m.drop_pair:
        hi,lo=m.enc.hi_model,m.enc.lo_model
        active=m.visible[m.users].float()[:,None]
        w=torch.exp2(.5*torch.arange(x.size(1),device=x.device))
        for U,V in [(hi.U_e,hi.V_e),(lo.U_s,lo.V_s)]:
            v=F.normalize(V,dim=1);u=F.normalize(U[m.users],dim=1)*active
            toks=F.embedding(x,F.pad(v,(0,0,0,1)))
            p=F.normalize((toks*w[None,:,None]).cumsum(1)[row,pos],dim=-1)
            q.append(F.normalize(p+u[row],dim=1));r.append(v)
    return torch.cat(q,1),torch.cat(r,1)
@torch.no_grad()
def graph_votes(m,x,row,pos,j,n,cols=None,y=None):
    # Same 128-neighbor prefix votes, accumulated only in requested columns.
    index,v=m.lookup[j]
    width=len(cols)+1 if cols is not None else n
    result=torch.zeros((len(row),width),device=x.device)
    if cols is not None:
        lookup=torch.zeros(n,dtype=torch.long,device=x.device)
        lookup[cols]=torch.arange(1,width,device=x.device)
    for sl in range(0,len(row),1024):
        part=slice(sl,sl+1024)
        seq=x[row[part]]
        dist=pos[part,None]-torch.arange(x.size(1),device=x.device)
        a=(dist>=0).float()*torch.exp2(-.5*dist.clamp_min(0).float())
        a*=((pos[part]+1)/a.sum(1))[:,None]
        ids=index[seq].flatten(1).long()
        votes=(v[seq]*a[:,:,None]).flatten(1)
        if cols is None:result[part].scatter_add_(1,ids,votes)
        else:
            result[part].scatter_add_(1,lookup[ids],votes)
            result[part,0]=((ids==y[part,None])*votes).sum(1)
    return result.mul_(100.).log1p_()
def loss_large(m,b,x,row,pos,j,z,y,gen):
    # One independent uniform column panel per optimizer update. Other positives
    # remain eligible as in full softmax. Remove any duplicate of the current target.
    q,r=queries(m,x,row,pos,j,z)
    cols=torch.randperm(b.n,device=x.device,generator=gen)[:1024]
    poslogit=(q*r[y]).sum(1)+m.out.bias[y]
    neg=q@r[cols].T+m.out.bias[cols]
    logits=torch.cat([poslogit[:,None],neg.masked_fill(cols==y[:,None],-torch.inf)],1)
    if j:
        g=graph_votes(m,x,row,pos,j,b.n,cols,y)
        logits=logits+F.softplus(m.strength(z[row,pos]))*g
    return F.cross_entropy(logits,torch.zeros(len(y),dtype=torch.long,device=x.device))
@torch.no_grad()
def predict_batches(m,b,part):
    m.eval()
    x,_,c=b.s[part];idx=b.indices[part]
    f=m.encode(b.frames[3])
    for start in range(0,len(x),256):
        sl=slice(start,start+256);a=x[sl]
        z=m.predict(a,idx[sl],f)
        yield sl,m.logits(z,a,torch.arange(len(a),device=a.device),(a<b.n).sum(1)-1,3)
@torch.no_grad()
def valid_large(m,b):
    c=b.s['valid'][2];r=[]
    for sl,z in predict_batches(m,b,'valid'):
        a=z.gather(1,c[sl]);r.append(1+(a>a[:,:1]).sum(1))
    t=torch.cat(r).cpu().numpy()
    return (100*np.array([(1/t).mean(),(t<=10).mean(),((t<=10)/np.log2(1+t)).mean()])).tolist()
def train(sets,total,mode,seed,big=True,factory=make,extra=None):
    corpus='expanded' if big else 'douban'
    path=out/corpus/f'{mode}_{seed}';path.mkdir(parents=True,exist_ok=True)
    if (path/'valid.json').exists():return
    start=time.time()
    torch.manual_seed(seed);torch.cuda.reset_peak_memory_stats()
    gen=torch.Generator(device='cuda').manual_seed(seed+890)
    ms=[factory(b,mode,big) for b in sets]
    for m in ms[1:]:m.enc.lo_model.user_hyper_gcn_lo.load_state_dict(ms[0].enc.lo_model.user_hyper_gcn_lo.state_dict())
    opts=[torch.optim.Adam(m.parameters(),lr=.003,foreach=False) for m in ms]
    w=np.array([int((b.s['train'][1]>=0).sum()) for b in sets],float)
    best=-1;hist=[];teachers=[None]*len(ms)
    for rnd in range(1,26):
        round_cooling.cool()
        for m,b,opt,teacher in zip(ms,sets,opts,teachers):
            m.train();x=b.s['train'][0];batches=[]
            for j,(ix,targets) in enumerate(b.groups):
                for u in ix[torch.randperm(len(ix),device='cuda')].split(896):batches.append((j,u))
            for index in torch.randperm(len(batches)).tolist():
                j,u=batches[index]
                y=b.groups[j][1][u];row,pos=(y>=0).nonzero(as_tuple=True)
                opt.zero_grad(set_to_none=True)
                f=m.encode(b.frames[j])
                z=m.predict(x[u],u,f)
                if big:loss=loss_large(m,b,x[u],row,pos,j,z,y[row,pos],gen)
                else:loss=F.cross_entropy(m.logits(z,x[u],row,pos,j),y[row,pos])
                if j>0:
                    msg=None if teacher is None else teacher[j]
                    dummy=msg is not None and msg[0] is None
                    loss=loss+m.aux(u,None if dummy else msg,b.frames[j],f)
                    if dummy:
                        count=int((b.frames[j][3][u]&msg[1][u]).sum())
                        if count:torch.randperm(count,device='cuda')
                    if extra is not None:loss=loss+extra(m,b,u,j)
                loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
                del z,f,loss
        if extra is not None:extra.refresh(ms,sets,rnd)
        if mode.endswith('silent') or extra is not None:teachers=sync(ms,sets,w/w.sum(),total,'silent')
        else:teachers=aggregate(ms,sets,w/w.sum(),total,'stream')
        vs=[valid_large(m,b) for m,b in zip(ms,sets)] if big else [stats(q).tolist() for q in evaluate(ms,sets,'valid')]
        hist.append(vs);val=np.mean(vs,0)[0]
        print(corpus,mode,seed,rnd,round(val,4),round(time.time()-start,1),int(torch.cuda.max_memory_allocated()/1e6),flush=True)
        if val>best:
            best=val;at=rnd
            torch.save([m.state_dict() for m in ms],path/'best.pt')
        elif rnd-at>=4:break
    result=dict(mode=mode,seed=seed,best=at,score=best,history=hist,seconds=time.time()-start,peakMB=torch.cuda.max_memory_allocated()/1e6)
    if extra is not None:result['distillation']=extra.stats
    (path/'valid.json').write_text(json.dumps(result,indent=1))
if __name__=='__main__':
    bs,total=prepare(True)
    for seed in map(int,sys.argv[1].split(',')):
        for mode in sys.argv[2:]:
            train(bs,total,mode,seed)
            gc.collect()
