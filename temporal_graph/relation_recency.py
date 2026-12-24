"""Post-hoc query intervention. The peer library, local history, weights and catalog are fixed."""
from relation_top import full_prior
from relation_rolling import *
from relation_edges import shuffled,top_k
from relation_report import estimate
from relation_forward import profiles,relation
repeats=8
def fresh_rows(old,new):
    diff=(new-old).maximum(0);diff.eliminate_zeros()
    return np.diff(diff.indptr)>0
def budget(old,new,rows):
    # Match the old count, prioritizing new-year items. Uniform draw within a year.
    rng=np.random.default_rng(9043);col=[];ptr=[0]
    for i in rows:
        x=old.indices[old.indptr[i]:old.indptr[i+1]]
        y=new.indices[new.indptr[i]:new.indptr[i+1]]
        first=rng.permutation(np.setdiff1d(y,x))
        tail=rng.permutation(np.intersect1d(y,x))
        v=np.concatenate([first,tail])[:len(x)]
        assert len(v)==len(x)
        col.extend(v);ptr.append(len(col))
    return sp.csr_matrix((np.ones(len(col),'f'),col,ptr),shape=(len(rows),old.shape[1]))
def query_ops(b,ds,ix,j):
    cache=out/b.tag/(b.domain+str(j))
    ops=source_ops(b,j);result={}
    for s,(inv,w,e,prior) in ops.items():
        z=np.load(cache/(s+'ids.npz'))
        prev=ds[s][1][j-1][z['b']]
        now=ds[s][3][j-3][z['b']]
        fresh=fresh_rows(prev,now);local=inv[ix]
        where=np.flatnonzero(local>=0);u=local[where]
        # Keep the same source-frequency discount based on all source users.
        scale=(ds[s][3][j-3].sum(0).A1+4)**(-.25)
        right=relation(now,scale).T.tocsr()
        def edges(x,donor):
            chunks=[]
            for i in range(0,len(u),128):
                sl=slice(i,i+128)
                k=(relation(x[sl],scale)@right).tocsr()
                r=np.repeat(np.arange(len(u[sl])),np.diff(k.indptr))
                k.data[(k.indices==u[sl][r])|(k.indices==donor[sl][r])]=0
                k.eliminate_zeros();k=top_k(k,96);k.data**=2
                chunks.append(k)
            k=sp.vstack(chunks,format='csr')
            return (sp.diags(1/(.12+k.sum(1).A1))@k).tocsr()
        a=np.full(len(ix),-1,'i');a[where]=np.arange(len(u))
        variants={'current':w[u],'previous':edges(prev[u],u),'equal':edges(budget(prev,now,u),u)}
        for seed in range(repeats):
            # Match source length AND activity this year; leave inactive sources intact.
            p=shuffled(np.diff(now.indptr)*2+fresh,np.random.default_rng(2001+seed))
            donor=np.where(fresh[u],p[u],u)
            variants['perm'+str(seed)]=edges(now[donor],donor)
        result[s]={name:(a,k,e,prior) for name,k in variants.items()}
    return result
@torch.no_grad()
def study(tag,seed):
    big=tag=='expanded';bs,_=ready(big)
    ds=dict(profiles(tag,data(big)))
    mode='recent_silent'
    path,ms,_=load(bs,big,mode,seed)
    coeff=json.loads((pub/f'{tag}_{mode}_{seed}_rolling.json').read_text())['coeff']
    report={}
    for j,part in [(3,'valid'),(4,'test')]:
        recent={d:u[fresh_rows(prev[j-1],now[j-3])] for d,(u,prev,ys,now) in ds.items()}
        ids=[];scores=defaultdict(list);stored={};replay={}
        for b,m in zip(bs,ms):
            d=b.domain
            if j==4:b.h.append(ds[d][3][1])
            x,_,c=b.s[part]
            u=b.indices[part].cpu().numpy()
            gid=b.gids.cpu().numpy()[u]
            pick=~np.isin(gid,recent[d])&np.isin(gid,np.concatenate([r for k,r in recent.items() if k!=d]))
            ids.append(gid[pick]);stored[d+'/uid']=gid[pick]
            ops=query_ops(b,ds,u[pick],j)
            all_rows=source_ops(b,j)
            names=list(next(iter(ops.values())))
            center=train_center(m,b);coef=coeff[d]
            track=defaultdict(list);total=0
            for sl,z in predict_batches(m,b,part):
                take=np.flatnonzero(pick[sl])
                if not len(take):continue
                base=(full_prior(b,part,sl)+coef['local']*(z-center))[gpu(take)]
                def add(name,y):track[name].append(ranks(y,x[sl][gpu(take)],c[sl][gpu(take)]))
                add('local',base)
                indices=total+np.arange(len(take))
                for name in names:
                    # Retain the exact addition order of relation_rolling, even for near ties.
                    term=0
                    for domain,variants in ops.items():
                        # Reproduce the exact CSR reductions used by the reference query batches.
                        v=(signal(all_rows[domain],u[sl])[gpu(take)] if name=='current' else signal(variants[name],indices))
                        term=term+coef['weights'][domain]*v
                    add(name,base+term)
                total+=len(take)
            for k,v in track.items():
                r=np.concatenate(v,1)
                stored[d+'/'+k]=r
                scores[k].append(100/r)
            if part=='test':
                ref=np.load(path/'rolling.npz')
                for k,prev in [('local','local'),('current','real')]:
                    diff=stored[d+'/'+k]-ref[d+'/'+prev][:,pick]
                    # Keep all arms from this pass. Log one-place rank changes on
                    # GPU replay rather than conditioning the analysis on exact ties.
                    current=stored[d+'/'+k]
                    replay[d+'/'+k]=dict(changed=(diff!=0).sum(1).tolist(),
                        max_places=abs(diff).max(1).tolist(),
                        mrr_delta_pp=(100/current-100/ref[d+'/'+prev][:,pick]).mean(1).tolist())
                    if abs(diff).max()>1: raise RuntimeError((d,k,replay[d+'/'+k]))
        np.savez(path/('recency_'+part+'.npz'),**stored)
        scores['wrong']=[np.mean([scores['perm'+str(r)][i] for r in range(repeats)],0) for i in range(3)]
        mask=[np.ones(len(q),bool) for q in ids]
        pairs={a+'-'+b:(scores[a],scores[b]) for a,b in [('current','local'),('current','wrong'),('current','previous'),('equal','previous')]}
        rec=dict(domains=list(ds),sizes=list(map(len,ids)),deltas=estimate(pairs,ids,mask),
                 results={k:np.array([v.mean(1) for v in vs]).tolist() for k,vs in scores.items()})
        if replay:rec['replay']=replay
        report[part]=rec
        print(tag,part,rec['sizes'],{k:np.round(v[1],4).tolist() for k,v in rec['deltas'].items()},flush=True)
    (pub/(tag+'_recency_'+str(seed)+'.json')).write_text(json.dumps(report,indent=1))
if __name__=='__main__':study(sys.argv[1],int(sys.argv[2]))
