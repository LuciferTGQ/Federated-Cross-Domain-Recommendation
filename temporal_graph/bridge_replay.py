"""Matched accounts over two dates, identical donors, and frozen-message interventions.
All contrasts are diagnostic. The returning-account stratum is unknown at time 5.
"""
from bridge_assignment import envelope,random_ranks
from bridge_choice import *
from bridge_report import resolve
from credit_report import bootstrap
from credit_model import write
from sparse_summary import metrics
from collections import defaultdict
out=root/'replay'
def restricted(t,d,j):
    z=ed.load(t,d,j);mask=z['y']>=0
    u=z['row'][mask]
    return NS(z=z,users=u,uid=z['uid'][u],y=z['y'][mask],t=t,domain=d,j=j,n=int(z['n']))
def mixed(t,d,e,p,rows):
    src=ed.load(t,d,p);T=normalized(ed.matrix(src))
    # Use source graph at e, target-domain neighbor histories at p.
    sources=[]
    for k in (0,1):
        E=sp.load_npz(ed.directory(t,d,e)/f'real{k}.npz')
        v=cast(E,T,rows,src['x'][rows])
        W=sp.csr_matrix((v['values'],v['index'],v['offset']),shape=(len(rows),T.shape[1]))
        sources.append(NS(W=W,pi=v['pi'],mass=v['confidence']))
    return NS(sources=sources)
def plan(v,idx):
    order=np.tile(np.arange(len(idx[5]))[:,None],(1,100))
    code=np.floor(np.log2(v[5].z['length'][v[5].users[idx[5]]])).astype(int)
    for j in [5,6]:
        for entry in v[j].bank.sources:code=code*2+(entry.mass[idx[j]]>0)
    rng=np.random.default_rng(22701)
    for k in np.unique(code):
        r=np.flatnonzero(code==k)
        for i in range(1,100):order[r,i]=rng.permutation(r)
    return order
@torch.no_grad()
def run(t,d):
    dest=out/t;dest.mkdir(exist_ok=True,parents=True)
    path=dest/f'{d}.npz'
    if path.exists():return
    start=time.time();v={j:restricted(t,d,j) for j in [5,6]}
    uid,ix,iy=np.intersect1d(v[5].uid,v[6].uid,return_indices=True)
    idx={5:ix,6:iy};rows=v[5].users[ix]
    assert len(uid)==len(v[6].uid) and np.array_equal(rows,v[6].users[iy])
    for j in [5,6]:v[j].bank=make_bank(v[j],'real',v[j].users)
    donor=plan(v,idx)
    result=defaultdict(list);gates={};models=[]
    pars=[json.loads((resolve('choice',t,d,s)/'fit.json').read_text()) for s in ed.seeds]
    for j in [5,6]:
        round_cooling.cool()
        b=bundle(t,d,j);z=b.z
        stats=st.make(z)
        W=[];models=[]
        for s in ed.seeds:
            m=ev.read_net(b,s,'local')
            models.append(ev.prepare(m,b,rows,{'off':('off',None)})['off'])
            cfg=json.loads((ev.home(t,d,s)/'params.json').read_text())
            W.append(gpu(np.array(cfg['blend']['params'],'f')))
        y=gpu(v[j].y[idx[j]]).long()
        if j==6:
            old_graph=mixed(t,d,5,6,rows);old_history=mixed(t,d,6,5,rows)
        buffers=[[] for _ in ed.seeds];per=[[] for _ in ed.seeds]
        weights=[[] for _ in ed.seeds];prefix='t'+str(j)+'_'
        for start_i in range(0,len(uid),96):
            sl=slice(start_i,start_i+96);u=rows[sl];r=idx[j][sl]
            bank=v[j].bank
            M=raw_vote(bank,r)
            if j==6:
                aging={'oldBoth':raw_vote(v[5].bank,ix[sl]),'oldGraph':raw_vote(old_graph,sl),
                       'oldHistory':raw_vote(old_history,sl)}
            G=ev.votes(b,u);hist=b.h[u].tocoo()
            blocks=[[] for _ in W]
            for sub,k,a in st._blocks(stats,u):
                if k==4:knn=gpu(a)
                else:
                    Q=gpu(a)
                    for group,w in zip(blocks,W):group.append(knn*w[4]+Q*w[5])
            for si,(s,m,w,fit) in enumerate(zip(ed.seeds,models,W,pars)):
                a=torch.cat(blocks[si])+gpu(stats.F)@w[:4]+(ev.raw(m,G,sl)-m.mean)*w[6]
                a[gpu(hist.row).long(),gpu(hist.col).long()]=-torch.inf
                feat=design(a,M,bank.x[gpu(r).long()])[0].cpu().numpy()
                g=infer(feat,fit['personal']).astype('f')
                weights[si].append(g);buffers[si].append((sl,envelope(a,M,y[sl])))
                items=torch.arange(b.n,device='cuda')
                def rank(x):
                    ref=x.gather(1,y[sl,None])
                    return (1+((x>ref)|((x==ref)&(items<y[sl,None]))).sum(1)).cpu().numpy()
                record={'local':rank(a),'fixed':rank(a+(M*gpu(infer(feat,fit['constant']).astype('f'))[:,None]).sum(2))}
                if j==6:
                    prev=gpu(gates[5][si,sl])[:,None]
                    for k,Y in dict(**aging,newBoth=M).items():
                        record[k]=rank(a+(Y*prev).sum(2))
                per[si].append(record)
        gates[j]=np.stack([np.concatenate(group) for group in weights])
        for si,s in enumerate(ed.seeds):
            for k in per[si][0]:result[prefix+k].append(np.concatenate([a[k] for a in per[si]]))
            pool=gpu(gates[j][si][donor])
            R=np.concatenate([random_ranks(env,pool[sl]) for sl,env in buffers[si]])
            with np.load(resolve('choice',t,d,s)/f'{j}.npz') as f:
                ref=f['real'][idx[j]]
                m=R[:,0]!=ref
                if m.any():
                    print('rounding',t,d,s,j,m.sum(),abs(R[:,0]-ref).max(),ref[m].min(),flush=True)
                    assert abs(R[:,0]-ref).max()<=3 and ref[m].min()>128
            result[prefix+'pool'].append(R)
        del b,models,buffers,stats
        gc.collect();torch.cuda.empty_cache()
    np.savez(dest/f'{d}.part.npz',uid=uid,g5=gates[5],g6=gates[6],**{k:np.stack(w).astype('i') for k,w in result.items()})
    (dest/f'{d}.part.npz').replace(path)
    print(t,d,len(uid),round(time.time()-start,1),flush=True)
def report(t,tab):
    ids=[];X=defaultdict(list);all_m=[]
    for d in ed.domains[t]:
        with np.load(out/t/f'{d}.npz') as f:
            ids.append(f['uid']);A={k:metrics(f[k]).mean(0) for k in f if k.startswith('t')}
            l,h=f['g5'].ravel(),f['g6'].ravel()
            ix=(l>0)&(h>0)
            tab['stability'].append([t,d,len(ids[-1]),ix.sum(),float(np.corrcoef(l[ix],h[ix])[0,1]),
                         np.mean(abs(l[ix]-h[ix])),np.mean((l>0)!=(h>0))])
        all_m.append([A['t5_pool'].mean(0),A['t6_pool'].mean(0)])
        X['local'].append(np.zeros_like(A['t6_local']))
        for p in ['t5_','t6_']:
            X[p+'interest'].append(A[p+'pool'][:,0]-A[p+'local'])
            X[p+'assignment'].append(A[p+'pool'][:,0]-A[p+'pool'][:,1:].mean(1))
            X[p+'fixed'].append(A[p+'fixed']-A[p+'local'])
        for k in ['oldBoth','oldGraph','oldHistory','newBoth']:
            X[k].append(A['t6_'+k]-A['t6_local'])
        X['assignment_change'].append(X['t6_assignment'][-1]-X['t5_assignment'][-1])
        X['weight_update'].append(X['t6_interest'][-1]-X['newBoth'][-1])
        X['peer_update'].append(X['newBoth'][-1]-X['oldGraph'][-1])
        X['history_update'].append(X['oldGraph'][-1]-X['oldBoth'][-1])
        X['fixed_message_change'].append(X['oldBoth'][-1]-X['t5_interest'][-1])
    point,rep=bootstrap(ids,X,list(X))
    for k in X:
        if k=='local':continue
        lo,hi=np.percentile(rep[k],[2.5,97.5],axis=0)
        for i,key in enumerate(['MRR','HR10','NDCG10']):
            tab['replay'].append([t,k,key,point[k][i],lo[i],hi[i],*[v.mean(0)[i] for v in X[k]]])
    for p,V in zip([5,6],np.mean(all_m,0)):
        for i,key in enumerate(['MRR','HR10','NDCG10']):
            tab['donors'].append([t,p,key,V[0,i],V[1:,i].mean(),int((V[1:,i]>=V[0,i]-1.e-10).sum())])
if __name__=='__main__':
    out.mkdir(exist_ok=True,parents=True);tab=defaultdict(list)
    for t,ds in ed.domains.items():
        for d in ds:run(t,d)
        report(t,tab)
    write(out,'replay','data term metric delta low high domain1 domain2 domain3',tab['replay'])
    write(out,'stability','data domain n active_seed_pairs correlation mean_abs_change activation_change_rate',tab['stability'])
    write(out,'donors','data period metric observed random_mean ge99',tab['donors'])
