"""Session-order HCDR, domain-local identities. No fabricated global timestamps or user matches."""
import cover_mbg_data as mb
from relation_backbone import *
from sequence import exchange
from sparse_summary import metrics
def build(d):
    p=mb.home/d
    u,X,ll,n=mb.read(d,'train')
    U=int((mb.data/d/'item_users.txt').read_text())
    x=gpu(X[:,:15]).long();y=gpu(X[:,1:]).long()
    y[y==n]=-1
    q=SimpleNamespace(domain=d,gids=gpu(np.arange(U)),n=n,lookup=[None],frames=[None],
                      s={'train':(x,y,None)},indices={'train':gpu(u).long()},groups=[])
    for t in ['valid','test']:
        z=np.load(p/(t+'.npz'))
        q.indices[t]=gpu(z['ids']).long()
        q.s[t]=(gpu(z['x']).long(),None,gpu(z['c']).long())
    for j,w in enumerate([2,5,16],1):
        z=np.load(p/f'look{j}.npz')
        q.lookup.append((gpu(z['idx']),gpu(z['v'])))
        q.frames.append(frame(sp.load_npz(p/f'h{j}.npz'),j))
        ix=torch.arange(1,16,device='cuda')
        local=y.masked_fill((ix<[1,2,5][j-1])|(ix>=w),-1)
        q.groups.append((torch.where((local>=0).any(1))[0],local))
    assert sum(int((v>=0).sum()) for _,v in q.groups)==int((y>=0).sum())
    return q
@torch.no_grad()
def infer(m,b,t):
    m.eval();x,_,c=b.s[t]
    features=m.encode(b.frames[3])
    scores=[]
    for i in range(0,len(x),192):
        sl=slice(i,i+192);part=x[sl]
        z=m.predict(part,b.indices[t][sl],features)
        p=m.logits(z,part,torch.arange(len(part),device='cuda'),(part<b.n).sum(1)-1,3)
        scores.append(p.gather(1,c[sl]))
    return torch.cat(scores).cpu().numpy()
def ranks(v):return 1+(v[:,1:]>v[:,:1]).sum(1)
def run(bs,mode,seed=42):
    path=mb.home/(mode+str(seed));path.mkdir(exist_ok=True)
    if (path/'report.json').exists():return
    start=time.time();torch.manual_seed(seed)
    gen=torch.Generator(device='cuda').manual_seed(seed+890)
    ms=[make(b,'recent',True) for b in bs]
    for m in ms[1:]:m.enc.lo_model.user_hyper_gcn_lo.load_state_dict(ms[0].enc.lo_model.user_hyper_gcn_lo.state_dict())
    opts=[torch.optim.Adam(m.parameters(),lr=.003,foreach=False) for m in ms]
    w=np.array([int((b.s['train'][1]>=0).sum()) for b in bs],float)
    best=-1;hist=[]
    start_at=1
    if (path/'last.pt').exists():
        p=torch.load(path/'last.pt',map_location='cpu',weights_only=False,mmap=True)
        for m,v,o,t in zip(ms,p['models'],opts,p['opts']):
            m.load_state_dict(v);o.load_state_dict(t)
        hist=p['hist'];start_at=len(hist)+1;best=p['best'];at=p['at']
        gen.set_state(p['gen']);torch.set_rng_state(p['cpu']);torch.cuda.set_rng_state(p['cuda'])
        del p
    for rnd in range(start_at,13):
        round_cooling.cool()
        for m,b,opt in zip(ms,bs,opts):
            m.train();x=b.s['train'][0];batches=[]
            for j,(ix,target) in enumerate(b.groups):
                for u in ix[torch.randperm(len(ix),device='cuda')].split(1280):batches.append((j,u))
            for idx in torch.randperm(len(batches)).tolist():
                j,u=batches[idx]
                y=b.groups[j][1][u];row,pos=torch.where(y>=0)
                opt.zero_grad(set_to_none=True)
                f=m.encode(b.frames[j]);uid=b.indices['train'][u]
                z=m.predict(x[u],uid,f)
                loss=loss_large(m,b,x[u],row,pos,j,z,y[row,pos],gen)
                if j:loss=loss+m.aux(uid,None,b.frames[j],f)
                loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
                del f,loss,z
        if mode=='filters':exchange(ms,w/w.sum(),('enc.lo_model.user_hyper_gcn_lo.',))
        elif mode=='federated':exchange(ms,w/w.sum(),('enc.lo_model.user_hyper_gcn_lo.','seq.'))
        elif mode!='local':raise ValueError(mode)
        valid=[metrics(ranks(infer(m,b,'valid'))).mean(0) for m,b in zip(ms,bs)]
        val=float(np.mean(valid,0)[0]);hist.append(np.asarray(valid).tolist())
        print(mode,rnd,round(val,4),round(time.time()-start,1),round(torch.cuda.max_memory_allocated()/1e6),flush=True)
        if val>best:
            best=val;at=rnd
            torch.save([m.state_dict() for m in ms],path/'best.pt')
        elif rnd-at>=4:break
        if rnd%3==0:
            torch.save(dict(models=[m.state_dict() for m in ms],opts=[o.state_dict() for o in opts],
                hist=hist,best=best,at=at,gen=gen.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()),path/'part.pt')
            (path/'part.pt').replace(path/'last.pt')
    del opts
    scores={}
    for m,b,state in zip(ms,bs,torch.load(path/'best.pt',map_location='cpu',weights_only=True)):
        m.load_state_dict(state)
        for t in ('valid','test'):
            z=infer(m,b,t)
            np.save(path/(b.domain+'_'+t+'.npy'),z)
            if t=='test':scores[b.domain]=metrics(ranks(z)).mean(0).tolist()
    macro=np.mean(list(scores.values()),0).tolist()
    (path/'report.json').write_text(json.dumps(dict(mode=mode,seed=seed,best=at,history=hist,test=scores,macro=macro,seconds=time.time()-start),indent=1))
    print(mode,'test',macro,flush=True)
if __name__=='__main__':
    bs=[build(d) for d in mb.ds]
    for mode in sys.argv[1:]:run(bs,mode);gc.collect();torch.cuda.empty_cache()
