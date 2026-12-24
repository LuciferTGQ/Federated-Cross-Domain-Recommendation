"""Same frozen training graph and ranking protocol across local and communicating arms."""
from relation_model import *
from pair_eval import ranks
from sparse_summary import metrics
from collections import defaultdict
alpha_grid=[0.,.25,.5,1.,2.,4.]
bridge_grid=[0.,.125,.25,.5,1.,2.]
old=Path('private/temporal_graph')
def priors(b,part,sl):
    d=b.domain
    if b.tag=='douban':
        name=(old/'pairing'/(d+'_direction.npy') if part=='test' else old/'transfer'/(d+'_valid_direction.npy'))
        return gpu(np.array(np.load(name,mmap_mode='r')[sl])).float(),None
    name=out/b.tag/(d+'3')/(part+'_prior.npy')
    p=np.load(name,mmap_mode='r')
    a=gpu(np.array(p[sl] if part=='test' else p[:,sl].transpose(1,0,2),copy=True,order='C'))
    return a[:,0],a[:,1]
def desc(z):
    u=F.normalize(z,dim=1);n=len(z)
    y=z-z.mean(0);cov=y.T@y/n
    return dict(cos=float((n*u.mean(0).square().sum()-1)/(n-1)),rms=float(z.square().mean().sqrt()),
                centered=float(y.norm()/z.norm()),dimensions=float(cov.trace().square()/cov.square().sum().clamp_min(1e-30)))
@torch.no_grad()
def probe(m,b):
    m.eval();a,v,r,mask,_=b.frames[3]
    m.encode(b.frames[3])
    lo=m.enc.lo_model
    return {k:desc(x[mask]) for k,x in dict(walk=r,project=lo.user_emb_rw(r),low=lo.U_s,high=m.enc.hi_model.U_e).items()}
def load(sets,big,mode,seed):
    folder=out/sets[0].tag/f'{mode}_{seed}'
    folder.mkdir(exist_ok=True)
    src=folder
    if not big and mode in ('recent','recent_silent','stream'):
        src=old/('stream'+str(seed)) if mode=='stream' else old/'pairing'/f'{"recent_fed" if mode=="recent" else mode}_{seed}'
    record=json.loads((src/('valid.json' if (src/'valid.json').exists() else 'done.json')).read_text())
    state=torch.load(src/'best.pt',map_location='cpu',weights_only=True)
    models=[]
    for b,t in zip(sets,state):
        m=create(b,mode,big);m.load_state_dict(t)
        models.append(m.eval())
    return folder,models,record

def bridge_setup(b,models,wrong):
    # Messages are source vectors and/or edges on overlap, transformed in the
    # receiving domain. No item table, target labels or future graphs are sent.
    result=[]
    for (j,s),(a,k) in b.evidence.items():
        if j!=3:continue
        t=np.load(out/b.tag/(b.domain+'3')/(s+'ids.npz'))
        p=t['p'] if wrong else np.arange(len(a))
        src=models[s].enc.lo_model.U_s[gpu(t['b'][p])]
        z=F.normalize(src-src.mean(0),dim=1)
        cov=z.T@z/len(z)
        val,vec=torch.linalg.eigh(cov.double())
        # Regularized whitening isolates weak preference directions.
        z=F.normalize((z@vec.float())*(val.float().clamp_min(0)+.2/z.size(1)).rsqrt(),dim=1)
        h=b.h[j][a]
        freq=gpu(h.sum(0).A1)
        scale=(128/(4+freq)).sqrt()
        prototypes=torch.sparse.mm(csr(h.T),z).T*scale
        # A sparse alternative retaining fine-grained co-consumption evidence.
        if wrong:k=k[p][:,p].tocsr()
        k=(sp.diags(1/(.12+k.sum(1).A1))@k).tocsr()
        e=sp.diags(1/np.diff(h.indptr).clip(min=1).astype('f'))@h
        pi=gpu(e.sum(0).A1/len(a))
        inv=np.full(len(b.gids),-1,'i');inv[a]=np.arange(len(a))
        result.append((inv,z,prototypes,scale,h,k,e,pi))
    return result
def transfer(ops,indices,n):
    dense=torch.zeros(len(indices),n,device='cuda')
    sparse=torch.zeros_like(dense);count=torch.zeros(len(indices),1,device='cuda')
    for inv,z,proto,scale,h,k,e,pi in ops:
        loc=inv[indices];rows=np.flatnonzero(loc>=0)
        if not len(rows):continue
        u=loc[rows];ix=gpu(rows)
        # Raw SELF term removed even if a user's earliest training item has
        # fallen out of the last 32 tokens used for the evaluation mask.
        q=z[gpu(u)]
        local=q@proto
        a,c=h[u].nonzero()
        local[gpu(a),gpu(c)]-=q.square().sum(1)[gpu(a)]*scale[gpu(c)]
        dense[ix]+=local
        w=k[u]
        votes=gpu((w@e).toarray())
        exposure=gpu(w.sum(1).A1)[:,None]
        # Empirical-Bayes log lift over mean item exposure in the SAME overlap pool.
        prior=.001+pi[None,:]
        sparse[ix]+=torch.log((votes+prior)/(exposure*pi[None,:]+prior))
        count[ix]+=1
    return {'ridge':dense/count.clamp_min(1),'lift':sparse/count.clamp_min(1)}
def sample(z,c):
    return 1+((z>z[:,:1])|((z==z[:,:1])&(c<c[:,:1]))).sum(1)
def check_scoring(m,b):
    # One agreement check on the columns and full softmax as actually used.
    x=b.s['valid'][0][:16];ix=b.indices['valid'][:16]
    f=m.encode(b.frames[3]);z=m.predict(x,ix,f)
    rows=torch.arange(len(x),device='cuda');pos=(x<b.n).sum(1)-1
    ref=m.logits(z,x,rows,pos,3)
    q,r=queries(m,x,rows,pos,3,z)
    cols=b.s['valid'][2][0];y=b.s['valid'][2][:16,0]
    l=q@r[cols].T+m.out.bias[cols];p=(q*r[y]).sum(1)+m.out.bias[y]
    g=graph_votes(m,x,rows,pos,3,b.n,cols,y)
    match=torch.cat((p[:,None],l),1)+F.softplus(m.strength(z[rows,pos]))*g
    target=torch.cat([ref[rows,y,None],ref[:,cols]],1)
    return float((match-target).abs().max())
@torch.no_grad()
def run(bs,big,mode,seed,use_bridge):
    tag=bs[0].tag
    stamp=pub/f'{tag}_{mode}_{seed}.json'
    # A published JSON alone cannot stand in for the per-query ranks needed downstream.
    if (out/tag/f'{mode}_{seed}'/'ranks.npz').exists() and stamp.exists() and (not use_bridge or 'bridge' in json.loads(stamp.read_text())):return
    start=time.time()
    path,ms,meta=load(bs,big,mode,seed)
    rec=dict(dataset=tag,mode=mode,seed=seed,training=meta)
    rec['diagnostics']={b.domain:probe(m,b) for b,m in zip(bs,ms)}
    if big and mode=='recent':rec['score_check']=[check_scoring(m,b) for b,m in zip(bs,ms)]
    models=dict(zip([b.domain for b in bs],ms))
    curves=[];opts={};channels=['ridge','lift'] if use_bridge else []
    vx={};ctrl={}
    for b,m in zip(bs,ms):
        d=b.domain;c=b.s['valid'][2];memory=defaultdict(list)
        ops=bridge_setup(b,models,False) if channels else None
        for sl,z in predict_batches(m,b,'valid'):
            memory['base'].append(z.gather(1,c[sl]))
            memory['prior'].append(priors(b,'valid',sl)[0])
            if channels:
                for name,val in transfer(ops,b.indices['valid'][sl].cpu().numpy(),b.n).items():
                    memory[name].append(val.gather(1,c[sl]))
        vx[d]={k:torch.cat(v) for k,v in memory.items()}
        curves.append([(100/sample(vx[d]['base']+a*vx[d]['prior'],c)).mean().item() for a in alpha_grid])
        del ops,memory
    curve=np.mean(curves,0);alpha=alpha_grid[np.argmax(curve)]
    rec['direction']=dict(grid=alpha_grid,curve=curve.tolist(),alpha=alpha)
    for name in channels:
        crows=[]
        for b in bs:
            q=vx[b.domain];c=b.s['valid'][2];base=q['base']+alpha*q['prior']
            crows.append([(100/sample(base+a*q[name],c)).mean().item() for a in bridge_grid])
        mean=np.mean(crows,0);opts[name]=bridge_grid[mean.argmax()]
        ctrl[name]=dict(alpha=opts[name],grid=bridge_grid,curve=mean.tolist(),domain=crows)
    if channels:rec['bridge']=ctrl
    print('validation',tag,mode,seed,alpha,round(max(curve),4),opts,flush=True)
    del vx
    rows={};rec['test']={}
    for b,m in zip(bs,ms):
        d=b.domain;x,_,c=b.s['test'];ids=b.indices['test'].cpu().numpy()
        track=defaultdict(list)
        present=np.zeros(len(b.gids),bool)
        for (j,s),(a,_) in b.evidence.items():
            if j==3:present[a]=True
        rows[d+'/overlap']=present[ids];rows[d+'/uid']=b.gids[b.indices['test']].cpu().numpy()
        bb=[bridge_setup(b,models,w) for w in (False,True)] if channels else []
        for sl,z in predict_batches(m,b,'test'):
            pr,tm=priors(b,'test',sl)
            def collect(name,y):track[name].append(ranks(y,x[sl],c[sl]))
            collect('raw',z);collect('prior',pr)
            if tm is not None:collect('time',tm)
            base=z+alpha*pr
            collect('direction',base);collect('fixed',z+2*pr)
            for op,suffix in zip(bb,['','_wrong']):
                for name,v in transfer(op,ids[sl],b.n).items():
                    collect(name+suffix,base+opts[name]*v)
                    collect(name+'_unit'+suffix,base+v)
        del bb
        for k,l in track.items():
            ranks_m=np.concatenate(l,1);rows[d+'/'+k]=ranks_m
            rec['test'].setdefault(k,{})[d]=metrics(ranks_m).mean(1).tolist()
    rec['macro']={k:np.mean(list(v.values()),0).tolist() for k,v in rec['test'].items()}
    np.savez(path/'ranks.npz',**rows)
    rec['eval_s']=time.time()-start
    stamp.write_text(json.dumps(rec,indent=1))
    print('test',mode,seed,{k:np.round(np.array(v)[:,0],4).tolist() for k,v in rec['macro'].items() if '_unit' not in k},int(rec['eval_s']),flush=True)
if __name__=='__main__':
    big=sys.argv[1]=='expanded';bs,_=ready(big)
    for seed in map(int,sys.argv[2].split(',')):
        for m in sys.argv[3:]:
            run(bs,big,m.rstrip('+'),seed,m.endswith('+'));gc.collect()
