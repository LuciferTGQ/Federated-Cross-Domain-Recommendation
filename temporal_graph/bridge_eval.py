"""Full catalog, shared temporal calibration, fixed controls on the same checkpoint.
Calibrate on period-4 positives observed strictly before period 5. Never use the
outcome of the current query to choose a calibration, memory or gate.
"""
from bridge_model import *
import bridge_stats as st
from renew_eval import fit
from sparse_summary import metrics
def home(t,d,s):return root/'rank'/t/d/str(s)
def center_users(b):
    return np.random.default_rng(17).permutation(len(b.x))[:1024]
@torch.no_grad()
def prepare(m,b,rows,spec):
    m.eval();feat=m.encode(b.graph)
    items=feat[1]
    seq=[];idx=gpu(np.r_[rows,center_users(b)]).long()
    for u in idx.split(384):
        X=b.x[u]
        seq.append(m.predict(X,u,feat)[torch.arange(len(u),device='cuda'),b.last[u]])
    hidden=torch.cat(seq);last=items[b.x[idx,b.last[idx]]]
    m.users=idx
    # Only the first 64 columns (the sequence state) vary among these interventions.
    parts=[]
    for u in idx.split(512):
        m.users=u
        q,R=rb.queries(m,b.x[u],torch.arange(len(u),device='cuda'),b.last[u],1,
                       torch.zeros((len(u),b.x.shape[1],64),device='cuda'))
        parts.append(q[:,64:])
    suffix=torch.cat(parts)
    reps={}
    for k,(mode,mem) in spec.items():
        h=hidden;strength=torch.zeros(len(idx),device='cuda')
        if mem is not None:
            delta,a=adapt(m,h,last,idx,b.last[idx],mem)
            strength=a.sigmoid()
            if mode=='unit':strength=torch.ones_like(strength)
            if mode=='mean':
                active=mem.mass[idx[len(rows):]]>0
                strength=torch.full_like(strength,float(strength[len(rows):][active].mean()))
            if mode=='shuffle':
                # Shuffle among active users in comparable prefix-length groups, with no outcome input.
                ix=idx.cpu().numpy()
                bins=np.floor(np.log2(b.z['length'][ix])).astype('i')
                live=mem.mass[idx].cpu().numpy()>0
                select=np.arange(len(idx))
                rng=np.random.default_rng(1159)
                for part in [(select<len(rows)),(select>=len(rows))]:
                    for val in np.unique(bins):
                        g=np.flatnonzero((bins==val)&live&part)
                        select[g]=rng.permutation(g)
                strength=strength[gpu(select)]
            h=h+delta*strength[:,None]
        q=torch.cat([h,suffix],1)
        reps[k]=NS(q=q[:len(rows)],table=R.T.contiguous() if not reps else next(iter(reps.values())).table,
              bias=m.out.bias,scale=F.softplus(m.strength(h)),mean=q[len(rows):].mean(0)@R.T+m.out.bias,
              gates=strength[:len(rows)].cpu().numpy())
    at=len(rows)
    for u in idx[len(rows):].split(128):
        G=rb.graph_votes(m,b.x[u],torch.arange(len(u),device='cuda'),b.last[u],1,b.n)
        for rec in reps.values():rec.mean+=(G*rec.scale[at:at+len(u)]).sum(0)/(len(idx)-len(rows))
        at+=len(u)
    return reps
def raw(r,G,sl):
    return r.q[sl]@r.table+r.bias+G*r.scale[sl][:len(G)]
def votes(b,rows):
    u=gpu(rows).long()
    return rb.graph_votes(b,b.x[u],torch.arange(len(u),device='cuda'),b.last[u],1,b.n)
@torch.no_grad()
def calibrate(b,ss):
    t,d=b.t,b.domain
    if all((home(t,d,s)/'params.json').exists() for s in ss):return
    z=b.z;end=int(ed.load(t,d,5)['cut'])
    eligible=np.flatnonzero((z['target_day']<end)&(z['y']>=0))
    rng=np.random.default_rng(8653)
    ix=np.sort(rng.permutation(eligible)[:4096]);q=z['row'][ix]
    # Exclude unavailable items even though the training embedding table allocates future slots.
    avail=np.flatnonzero(np.bincount(z['item'],minlength=b.n)>0)
    target=z['y'][ix]
    assert np.isin(target,avail).all()
    cols=rng.choice(avail,(len(q),513)).astype(int);cols[:,0]=target
    a,c=np.indices(cols.shape);a=a.ravel();c=c.ravel()
    while len(a):
        items=cols[a,c]
        invalid=((np.asarray(b.h[q[a],items]).ravel()>0)|(items==target[a]))&(c!=0)
        a=a[invalid];c=c[invalid]
        cols[a,c]=rng.choice(avail,len(a))
    X=gpu(st.gather(st.make(z),q,cols));base=fit(X,6)
    for s in ss:
        path=home(t,d,s);path.mkdir(exist_ok=True,parents=True)
        if (path/'params.json').exists():continue
        m=net(b,s)
        v=prepare(m,b,q,dict(warm=('off',None)))['warm']
        C=gpu(cols).long()
        heads=[]
        for i in range(0,len(q),128):
            sl=slice(i,i+128)
            a=raw(v,votes(b,q[sl]),sl)
            heads.append(a.gather(1,C[sl])-v.mean[C[sl]])
        params=fit(torch.cat((X,torch.cat(heads)[:,:,None]),2),7)
        info=dict(plain=base,blend=params,prior_queries=len(q),before=end)
        (path/'params.json').write_text(json.dumps(info))
        print('cal',t,d,s,len(q),np.round(params['params'],4),flush=True)
        del m,v
def read_net(b,s,arm):
    m=rb.make(b,'recent',True)
    m.trust=nn.Sequential(nn.Linear(10,16),nn.Tanh(),nn.Linear(16,1)).cuda()
    m.refine=nn.Linear(64,64,bias=False).cuda()
    path=root/'models'/b.t/b.domain/str(s)/arm/'model.pt'
    m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return m
def history_features(model,rows,w):
    # Build two calibrated alternatives from the exact same temporal operators.
    a=[];b=[]
    for sl,k,val in st._blocks(model,rows):
        if k==4:
            x=gpu(val);v=x*w[0][4];u=x*w[1][4]
        else:
            x=gpu(val);a.append(v+x*w[0][5]);b.append(u+x*w[1][5])
    return torch.cat(a)+gpu(model.F)@w[0][:4],torch.cat(b)+gpu(model.F)@w[1][:4]
@torch.no_grad()
def evaluate(b,model,s):
    t,d,j=b.t,b.domain,b.j
    folder=home(t,d,s)
    path=folder/f'{j}.npz'
    if path.is_file():return
    start=time.time()
    info=json.loads((folder/'params.json').read_text())
    w=[gpu(np.asarray(info[k]['params'],'f')) for k in ['plain','blend']]
    z=b.z;ix=np.flatnonzero(z['y']>=0);rows=z['row'][ix]
    y=gpu(z['y'][ix]).long()
    assert (b.last[gpu(rows).long()]>=0).all()
    mem=memory(b,s,['real','wrong'])
    reps=prepare(net(b,s),b,rows,{'warm':('off',None)})
    for arm,spec in [('local',{'local':('off',None)}),('wrong',{'wrong':('gate',mem['wrong'])}),
            ('real',{'real':('gate',mem['real']),'off':('off',None),'swap':('gate',mem['wrong']),
                'mean':('mean',mem['real']),'shuffle':('shuffle',mem['real']),'unit':('unit',mem['real'])})]:
        reps.update(prepare(read_net(b,s,arm),b,rows,spec))
    items=torch.arange(b.n,device='cuda')
    bucket={};tops=[];ids=[]
    def rec(name,A):
        A[seen_r,seen_i]=-torch.inf
        ref=A.gather(1,y[sl,None])
        assert torch.isfinite(ref).all()
        rank=1+((A>ref)|((A==ref)&(items<y[sl,None]))).sum(1)
        bucket.setdefault(name,[]).append(rank.cpu().numpy())
        if name=='local':
            val,col=A.topk(128,dim=1)
            tops.append(val.cpu().numpy());ids.append(col.cpu().numpy().astype('i'))
    for i in range(0,len(rows),128):
        sl=slice(i,i+128);q=rows[sl]
        a,bias=history_features(model,q,w)
        seen=b.h[q].tocoo();seen_r=gpu(seen.row).long();seen_i=gpu(seen.col).long()
        rec('stats',a)
        G=votes(b,q)
        for key,r in reps.items():
            x=raw(r,G,sl)
            rec('raw_'+key,x)
            # Masking before calibration is safe for unseen items. A zero neural coefficient
            # explicitly yields the statistical terms even on masked entries.
            rec(key,bias+(x-r.mean)*w[1][6])
    out={k:np.concatenate(v) for k,v in bucket.items()}
    active=mem['real'].mass[gpu(rows).long()].cpu().numpy()>0
    out.update(scores=np.vstack(tops),col=np.vstack(ids),uid=z['uid'][rows],all_n=len(z['row']),
               active=active,gates=reps['real'].gates,seconds=time.time()-start)
    np.savez(path.with_suffix('.part.npz'),**out);path.with_suffix('.part.npz').replace(path)
    print('eval',t,d,s,j,round(time.time()-start,1),'g',np.round([out['gates'][active].mean(),out['gates'][active].std()],3),flush=True)
def run(t,ds,ss,js):
    for d in ds:
        if all((home(t,d,s)/f'{j}.npz').exists() for s in ss for j in js):continue
        if not all((home(t,d,s)/'params.json').exists() for s in ss):
            b=bundle(t,d,4)
            calibrate(b,ss);del b
        for j in js:
            b=bundle(t,d,j);model=st.make(b.z)
            for s in ss:
                round_cooling.cool()
                evaluate(b,model,s)
            del b,model;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    t=sys.argv[1]
    run(t,sys.argv[3:] or ed.domains[t],ed.seeds,list(map(int,sys.argv[2].split(','))))
