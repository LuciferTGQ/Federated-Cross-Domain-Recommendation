"""Rolling graph inference, frozen neural weights. Source weights fit on validation only."""
from relation_eval import *
from relation_edges import rolling_history
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp

def source_ops(b,j,wrong=False,forward=False):
    base=out/b.tag/(b.domain+str(j))
    h=b.h[j];result={}
    for s in json.loads((base/'edges.json').read_text()):
        f=np.load(base/(s+'ids.npz'))
        a=f['a'];p=f['p']
        inv=np.full(len(b.gids),-1,'i');inv[a]=np.arange(len(a))
        e=sp.load_npz(base/(s+'_outcome.npz')) if forward else h[a]
        e=sp.diags(1/np.diff(e.indptr).clip(min=1).astype('f'))@e
        prior=gpu(e.sum(0).A1/len(a))
        if forward:
            suffix='_wrongfuture.npz' if wrong else '_future.npz'
            k=sp.load_npz(base/(s+suffix))
        else:
            k=sp.load_npz(base/(s+'.npz'))
            if wrong:k=k[p][:,p].tocsr()
            k=sp.diags(1/(.12+k.sum(1).A1))@k
        result[s]=(inv,k,e,prior)
    return result
def signal(op,ids):
    inv,k,e,prior=op
    u=inv[ids];rows=np.flatnonzero(u>=0)
    s=torch.zeros(len(ids),len(prior),device='cuda')
    if not len(rows):return s
    w=k[u[rows]]
    mass=gpu(w.sum(1).A1)[:,None]
    v=gpu((w@e).toarray())
    s[gpu(rows)]=torch.log((v+.001+prior)/(.001+(1+mass)*prior))
    return s
def time_prior(b,part,sl):
    if b.tag=='expanded':
        if part=='valid':return priors(b,part,sl)[1]
        return gpu(np.array(np.load(out/b.tag/(b.domain+'3')/'rolling.npy',mmap_mode='r')[sl,0]))
    d=b.domain;p=old/'flow'/(d+('3' if part=='valid' else '4'))
    w=json.loads(Path('temporal_graph/flow/rhythm.json').read_text())[d]['forward']
    x=sum(torch.einsum('ijk,k->ij',gpu(np.array(np.load(p/(n+'.npy'),mmap_mode='r')[sl])).float(),gpu(a)) for n,a in [('readout',w[:5]),('time',w[5:])])
    return x.gather(1,b.s[part][2][sl]) if part=='valid' else x
def train_center(m,b):
    # Suppress the double counting of popularity by the local prior and the GRU.
    # Sample only training rows and never center on the test cohort.
    x=b.s['train'][0]
    ids=np.random.default_rng(17).permutation(len(x))[:2048]
    f=m.encode(b.frames[3]);mean=0
    for u in gpu(ids).split(256):
        a=x[u];z=m.predict(a,u,f)
        mean=mean+m.logits(z,a,torch.arange(len(a),device='cuda'),(a<b.n).sum(1)-1,3).sum(0)
    return mean/len(ids)
def fit(offset,features,cap,ridge):
    # Conditional softmax with a fixed offset and weak L2 shrinkage.
    # Use chunked torch ops to avoid staging every validation candidate on the CPU.
    def loss(x):
        z=offset.clone()
        for a,b in zip(x,features):z.add_(b,alpha=float(a))
        l=(z.logsumexp(1)-z[:,0]).sum(dtype=torch.float64).item()+.5*ridge*x@x
        p=z.softmax(1);p[:,0]-=1
        grad=np.array([(p*b).sum().item() for b in features])+ridge*x
        return l,grad
    opt=minimize(loss,np.zeros(len(features)),jac=True,bounds=[(0,cap)]*len(features),method='L-BFGS-B',options={'ftol':1e-7})
    return opt.x.tolist()
def calib(m,b,center,forward=False,joint=False):
    c=b.s['valid'][2];ids=b.indices['valid'].cpu().numpy()
    ops=source_ops(b,3,forward=forward)
    vals=defaultdict(list)
    for sl,z in predict_batches(m,b,'valid'):
        vals['time'].append(time_prior(b,'valid',sl))
        vals['neural'].append((z-center).gather(1,c[sl]))
        for s,op in ops.items():vals[s].append(signal(op,ids[sl]).gather(1,c[sl]))
    v={k:torch.cat(rows) for k,rows in vals.items()};del vals
    prior=v['time'];neural=v['neural']
    a=fit(prior,[neural],1,4)[0]
    base=prior+a*neural
    if joint:
        # The local-only, transfer-only and joint fits use exactly the same
        # validation candidates. No test labels participate in any fit.
        ext=[v[s] for s in ops]
        stat=fit(prior,ext,2,4)
        theta=fit(prior,[neural]+ext,2,4)
        def loss(y):return float((y.logsumexp(1)-y[:,0]).mean())
        def slope(y):
            e=y.softmax(1)
            return [float((f[:,0]-(e*f).sum(1)).mean()) for f in ext]
        y0=prior+sum(w*f for w,f in zip(stat,ext))
        y1=prior+theta[0]*neural+sum(w*f for w,f in zip(theta[1:],ext))
        return dict(local=a,neural=theta[0],weights=dict(zip(ops,theta[1:])),stat=dict(zip(ops,stat)),
                    slopes=[slope(prior),slope(base)],valid_loss=list(map(loss,[prior,y0,base,y1])))
    weights=fit(base,[v[s] for s in ops],2,4)
    x=base+sum(w*v[s] for w,s in zip(weights,ops))
    return dict(local=a,weights=dict(zip(ops,weights)),
                validation=[float((100/sample(z,c)).mean()) for z in [prior,base,x]])
@torch.no_grad()
def rolling(bs,big,mode,seed,forward=False,joint=False):
    view=('joint' if forward else 'pooled') if joint else ('forward' if forward else 'rolling')
    tag=bs[0].tag;stamp=pub/f'{tag}_{mode}_{seed}_{view}.json'
    # A published JSON alone cannot stand in for the per-query ranks needed downstream.
    if (out/tag/f'{mode}_{seed}'/(view+'.npz')).exists() and stamp.exists():return
    start=time.time();p,ms,meta=load(bs,big,mode,seed)
    centers=[train_center(m,b) for b,m in zip(bs,ms)]
    coeff={b.domain:calib(m,b,a,forward,joint) for b,m,a in zip(bs,ms,centers)}
    print(tag,mode,seed,'valid',coeff,flush=True)
    rec=dict(mode=mode,dataset=tag,seed=seed,coeff=coeff,test={});rows={}
    for m,b,center in zip(ms,bs,centers):
        d=b.domain;record=coeff[d]
        x,_,c=b.s['test'];ids=b.indices['test'].cpu().numpy()
        a=record['local'];ops=source_ops(b,4,forward=forward);placebo=source_ops(b,4,True,forward)
        rows[d+'/uid']=b.gids[b.indices['test']].cpu().numpy()
        rows[d+'/overlap']=np.logical_or.reduce([op[0][ids]>=0 for op in ops.values()])
        track=defaultdict(list)
        for sl,z in predict_batches(m,b,'test'):
            t=time_prior(b,'test',sl);base=t+a*(z-center)
            def collect(k,y):track[k].append(ranks(y,x[sl],c[sl]))
            collect('time',t);collect('local',base)
            if joint:
                neural=t+record['neural']*(z-center)
                collect('cut',neural)
                for where,suffix in [(ops,''),(placebo,'_wrong')]:
                    with_graph=t.clone();with_model=neural.clone()
                    for s,op in where.items():
                        f=signal(op,ids[sl])
                        with_graph.add_(f,alpha=record['stat'][s])
                        with_model.add_(f,alpha=record['weights'][s])
                    collect('real' if not suffix else 'wrong',with_model)
                    collect('stat'+suffix,with_graph)
                continue
            for where,keys in [(ops,('real','stat','uniform')),(placebo,('wrong','stat_wrong','uniform_wrong'))]:
                term=0;mean=0
                for s,op in where.items():
                    u=signal(op,ids[sl])
                    term=term+record['weights'][s]*u
                    mean=mean+u/len(where)
                collect(keys[0],base+term);collect(keys[1],t+term);collect(keys[2],base+mean)
        for k,l in track.items():
            r=np.concatenate(l,1);rows[d+'/'+k]=r
            rec['test'].setdefault(k,{})[d]=metrics(r).mean(1).tolist()
    rec['macro']={k:np.mean(list(v.values()),0).tolist() for k,v in rec['test'].items()}
    np.savez(p/(view+'.npz'),**rows)
    rec['eval_s']=time.time()-start
    stamp.write_text(json.dumps(rec,indent=1))
    print(tag,mode,seed,{k:np.round(np.array(v)[:,0],4).tolist() for k,v in rec['macro'].items()},int(rec['eval_s']),flush=True)
if __name__=='__main__':
    big=sys.argv[1]=='expanded';bs,_=ready(big)
    for b in bs:b.h.append(rolling_history(b.domain,b.gids.cpu().numpy(),big))
    for seed in map(int,sys.argv[2].split(',')):
        for task in sys.argv[3:]:
            # Pooled + joint and annual + staged complete the two-factor comparison.
            mode=task.removesuffix(':pooled').rstrip('+')
            rolling(bs,big,mode,seed,task.endswith('+'),task.endswith(('++',':pooled')))
            gc.collect()
