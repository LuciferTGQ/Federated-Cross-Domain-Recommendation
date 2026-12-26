"""Can the last GRU update determine *where* external information belongs?
Paired follow-up on opened panels. No backbone retraining or new catalog outputs.
"""
from ev_online import *
from torch.nn import functional as F
@torch.no_grad()
def inputs(tag,s,d,j,train):
    state=rm.source(rm.folds[tag][0],d,s,j)
    p=rm.batch(rm.folds[tag][0],d,j,s,state,train)
    local=mirror(load_choice(tag,s,d,j,train))
    twin=json.loads((home/'mirror_models'/tag/f'{s}.json').read_text())
    w=gpu(np.asarray(twin['twin']['coef'])).to(p.base.dtype)
    p.anchor=forecast(local,w,'element')
    assert np.array_equal(p.uid,local.uid)
    # The recurrent network never sees the comparison outcome. z is its
    # fraction carried from the pre-item state (PyTorch GRU convention).
    z=torch.sigmoid(p.inner[1]+F.linear(p.previous,p.state['seq.weight_hh_l0'],p.state['seq.bias_hh_l0']).chunk(3,1)[1])
    # Circular rotation within accounts keeps the gate histogram exactly.
    p.branches=[]
    for m in p.memory:
        kept=m*z;update=m-kept;rot=m*z.roll(z.size(1)//2,dims=1)
        latent=torch.stack([kept,update,rot],2)*p.state['mix_logit'].sigmoid()
        out=torch.cat([torch.bmm(p.state['out.weight'][cols],v) for cols,v in zip(p.cols.split(128),latent.split(128))])
        slope=torch.einsum('ni,bik->bnk',p.state['strength.weight'],latent)
        evidence=torch.stack([1-2*local.rel,p.x[:,1],p.x[:,2],p.x[:,8],
            F.cosine_similarity(m,p.old-p.previous),F.cosine_similarity(m,p.previous),
            m.norm(dim=1),z.mean(1)],1)
        p.branches.append(NS(logit=out,slope=slope,feat=evidence))
    return p
def apply(p,c,name,wrong=False,perm=None):
    b=p.branches[int(wrong)]
    u=c[0];v=c[0] if name=='flat' else c[1]
    kept,updated,rot=b.logit.unbind(-1)
    a,h,r=b.slope.unbind(-1)
    if name=='rotated':
        shift=(u-v)*rot+v*(kept+updated);x=(u-v)*r+v*(a+h)
    else:
        shift=u*kept+v*updated;x=u*a+v*h
    if len(c)>2:
        coeff=2*torch.sigmoid(b.feat@c[2:])
        if perm is not None:coeff=coeff[perm]
        shift=shift*coeff[:,None];x=x*coeff[:,None]
    return p.anchor+shift+(F.softplus(p.bias+x)-F.softplus(p.bias))*p.graph
def learn(tag,s):
    f=home/'state_models'/tag/f'{s}.json'
    if f.exists():return json.loads(f.read_text())
    start=time.time();torch.cuda.reset_peak_memory_stats()
    tr=[inputs(tag,s,d,j,True) for d,j in frames(tag,rm.folds[tag][1])]
    result={'through':max(int(p.day.max()) for p in tr)}
    for k in ['flat','split','routed','wrong']:
        dim=1 if k=='flat' else 2
        n=8 if k in ('wrong','routed') else 0
        result[k]=fit(tr,lambda p,w:apply(p,w,k,k=='wrong'),[.1]*dim+[0.]*n,
                        np.array([2.]*dim+[6.]*n),[(0.,4.)]*dim+[(-3.,3.)]*n)
    result.update(seconds=time.time()-start,peakMB=torch.cuda.max_memory_allocated()/1e6)
    f.parent.mkdir(exist_ok=True,parents=True);f.write_text(json.dumps(result,indent=1))
    print(tag,s,round(result['seconds'],2),np.round(result['routed']['coef'][:2],4),flush=True)
    return result
@torch.no_grad()
def eval_state(name,tag,s,d,j,z):
    fn=path(name,s,d,j,'state')
    if fn.exists():return
    p=inputs(tag,s,d,j,False)
    assert z['through']<p.cut
    res={'uid':p.uid,'twin':rank(p,p.anchor)}
    c={k:gpu(np.asarray(z[k]['coef'],'f')) for k in ('flat','split','routed','wrong')}
    for k,v in c.items():
        res[k]=rank(p,apply(p,v,k,k=='wrong'))
        if k!='wrong':res[k+'_swap']=rank(p,apply(p,v,k,True))
    res['rotated']=rank(p,apply(p,c['routed'],'rotated'))
    res['no_gate']=rank(p,apply(p,c['routed'][:2],'split'))
    live=(p.memory[0].norm(dim=1)>0).cpu().numpy()
    rng=np.random.default_rng(499+s+7*j)
    ix=np.flatnonzero(live);a=[]
    for _ in range(32):
        perm=np.arange(len(live));perm[ix]=rng.permutation(ix)
        a.append(rank(p,apply(p,c['routed'],'routed',False,gpu(perm).long())))
    res['shuffle']=np.stack(a)
    fn.parent.mkdir(exist_ok=True,parents=True);np.savez_compressed(fn,**res)
def summarize(scopes):
    rows=defaultdict(list)
    for test,keys in scopes.items():
        d=defaultdict(list)
        for key in keys:
            for s in seeds:
                for fn in sorted((home/'state'/key/str(s)).glob('*.npz')):
                    with np.load(fn) as f:
                        for k in f:d[s,k].append(f[k])
        data={k:np.stack([np.concatenate(d[s,k],-1) for s in seeds]) for q,k in d if q==42}
        uid=data.pop('uid')[0]
        m={k:metrics(v).mean(1) if v.ndim==3 else metrics(v) for k,v in data.items()}
        for k,v in m.items():rows['results'].append([test,k,len(uid),*v.mean((0,1))])
        pairs=[('routed',k) for k in ['twin','routed_swap','flat','split','wrong','rotated','shuffle','no_gate']]
        pairs.extend([('flat','twin'),('split','twin'),('split','split_swap')])
        if any((v!=m['twin']).any() for v in m.values()):compare(test,'all',m,uid,rows,pairs)
        print(test,'routed minus twin',np.round((m['routed']-m['twin']).mean((0,1)),5),flush=True)
    for k,h in [('results','test arm n MRR HR10 NDCG10'),('pairs','test group n accounts arm reference metric delta low high seed42 seed2026 seed2027 min_delete max_delete')]:
        with (home/('state_'+k+'.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(h.split());w.writerows(rows[k])
if __name__=='__main__':
    task=tests|new
    for key,(tag,js) in task.items():
        tag='a18' if tag=='return' else tag
        for s in seeds:
            z=learn(tag,s)
            for d,j in frames(tag,js):eval_state(key,tag,s,d,j,z)
    summarize({k:[k] for k in task}|{'ama_base':['a17','a18','return'],'db_base':['d16','d17'],
        'db_revisit':['dr16','dr17'],'db_short':['fastd16','fastd17'],'ama_short':['fast17','fast18']})
