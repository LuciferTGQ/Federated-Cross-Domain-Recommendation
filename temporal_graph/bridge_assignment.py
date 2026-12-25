"""Assign the learned source-weight pair to 99 other comparable users.
Only comparisons that can reverse under a weight in [0,1]^2 need be retained.
The candidate set, local model and all source messages stay unchanged.
"""
from bridge_choice import *
from bridge_report import resolve
from credit_model import write
from credit_report import bootstrap
from sparse_summary import metrics
from collections import defaultdict

out=root/'assignment'
def envelope(a,m,y):
    # Keep a small tolerance for float32 near-ties. Exact scoring uses the
    # same sum order and item-index tie break as in bridge_choice.
    r=torch.arange(len(y),device='cuda')
    v=a[r,y];w=m[r,y,:]
    diff=m-w[:,None,:]
    margin=a-v[:,None]
    upper=margin+diff.clip(min=0).sum(2)
    lower=margin+diff.clip(max=0).sum(2)
    fixed=1+(lower>1.e-4).sum(1)
    row,col=torch.where((lower<=1.e-4)&(upper>=-1.e-4))
    edges=(row.int(),col.int(),a[row,col],m[row,col,:])
    return tuple(x.cpu() for x in (fixed,v,w,y,*edges))
def random_ranks(data,weights):
    fixed,v,w,y,row,col,b,m=[x.cuda() for x in data]
    val=v[:,None]+(w[:,None,:]*weights).sum(2)
    result=fixed[:,None].expand_as(val).clone()
    for start in range(0,len(row),160000):
        sl=slice(start,start+160000)
        ids=row[sl].long()
        z=b[sl,None]+(m[sl,None,:]*weights[ids]).sum(2)
        ref=val[ids]
        plus=(z>ref)|((z==ref)&(col[sl,None]<y[ids,None]))
        result.index_add_(0,ids,plus.long())
    return result.cpu().numpy()
def permutations(g,length,number):
    code=(g[:,0]>0)+2*(g[:,1]>0)+4*np.floor(np.log2(length)).astype(int)
    pool=np.repeat(g[:,None,:],100,axis=1)
    rng=np.random.default_rng(number)
    for k in np.unique(code):
        idx=np.flatnonzero(code==k)
        for r in range(1,100):pool[idx,r]=g[rng.permutation(idx)]
    return pool
@torch.no_grad()
def analyze(t,d,j):
    dest=out/t/d;dest.mkdir(exist_ok=True,parents=True)
    path=dest/f'{j}.npz'
    if path.exists():return
    start=time.time();b=bundle(t,d,j);z=b.z
    ix=np.flatnonzero(z['y']>=0);u=z['row'][ix];y=gpu(z['y'][ix]).long()
    bank=make_bank(b,'real',u)
    stats=st.make(z)
    fits=[];models=[];pars=[]
    for s in ed.seeds:
        model=ev.read_net(b,s,'local')
        models.append(ev.prepare(model,b,u,{'off':('off',None)})['off'])
        c=json.loads((ev.home(b.t,b.domain,s)/'params.json').read_text())
        pars.append(gpu(np.array(c['blend']['params'],'f')))
        fits.append(json.loads((resolve('choice',t,d,s)/'fit.json').read_text()))
    tables=[[] for _ in fits];coefs=[[] for _ in fits];ll=[[] for _ in fits]
    batch=128
    for start_i in range(0,len(ix),batch):
        sl=slice(start_i,start_i+batch);ids=u[sl]
        M=raw_vote(bank,sl)
        G=ev.votes(b,ids)
        hist=b.h[ids].tocoo()
        priors=[gpu(stats.F)@c[:4] for c in pars]
        # Generate the costly sparse products only once for all three seeds.
        for sub,k,v in st._blocks(stats,ids):
            if k==4:knn=gpu(v)
            else:
                pathscore=gpu(v)
                if sub.start==0:blocks=[[] for _ in fits]
                for group,w in zip(blocks,pars):group.append(knn*w[4]+pathscore*w[5])
        for i,(m,w,fit) in enumerate(zip(models,pars,fits)):
            a=torch.cat(blocks[i])+priors[i]+(ev.raw(m,G,sl)-m.mean)*w[6]
            a[gpu(hist.row).long(),gpu(hist.col).long()]=-torch.inf
            features,p=design(a,M,bank.x[sl]);features=features.cpu().numpy()
            g=infer(features,fit['personal']);coefs[i].append(g)
            gain=[]
            for weights in (g,infer(features,fit['constant'])):
                delta=(M*gpu(weights.astype('f'))[:,None,:]).sum(2)
                gain.append(delta.gather(1,y[sl,None]).squeeze(1)-(delta.exp()*p).sum(1).log())
            ll[i].append(torch.stack(gain,1).cpu().numpy())
            tables[i].append((sl,envelope(a,M,y[sl])))
    ranks=[]
    for i,s in enumerate(ed.seeds):
        g=np.concatenate(coefs[i])
        pool=gpu(permutations(g,z['length'][u],477+j*10+ed.domains[t].index(d)).astype('f'))
        values=np.concatenate([random_ranks(env,pool[sl]) for sl,env in tables[i]])
        with np.load(resolve('choice',t,d,s)/f'{j}.npz') as f:
            miss=np.flatnonzero(values[:,0]!=f['real'])
            if len(miss):
                diff=int(abs(values[:,0]-f['real']).max())
                pos=int(np.minimum(values[miss,0],f['real'][miss]).min())
                print('numerics',t,d,s,j,len(miss),diff,pos,flush=True)
                assert diff<=2 and pos>128
        ranks.append(values)
    np.savez(path,uid=z['uid'][u],ranks=np.stack(ranks).astype('i'),gain=np.stack([np.concatenate(a) for a in ll]))
    print(t,d,j,len(ix),round(time.time()-start,1),flush=True)
def summary():
    tab=defaultdict(list)
    for t,ds in ed.domains.items():
        for j in (5,6):
            ids=[];scores=[];all_gain=[]
            for d in ds:
                with np.load(out/t/d/f'{j}.npz') as f:
                    ids.append(f['uid']);scores.append(metrics(f['ranks']).mean(0));all_gain.append(f['gain'].mean(0))
            X=defaultdict(list)
            for v,g in zip(scores,all_gain):
                X['local'].append(v[:,1:].mean(1))
                X['personal'].append(v[:,0])
                X['gain'].append(np.column_stack([g,g[:,0]-g[:,1]]))
                X['zero'].append(np.zeros_like(v[:,0]))
            point,boot=bootstrap(ids,X,list(X))
            D=np.percentile(boot['personal']-boot['local'],[2.5,97.5],axis=0)
            G=np.percentile(boot['gain']-boot['zero'],[2.5,97.5],axis=0)
            means=[v.mean(0) for v in scores]
            L=[v.mean(0) for v in all_gain]
            for domain,m,h in zip(ds+['macro'],means+[np.mean(means,0)],L+[np.mean(L,0)]):
                for k,name in enumerate(['MRR','HR10','NDCG10']):
                    v=m[:,k]
                    tab['assignment'].append([t,j,domain,name,v[0],v[1:].mean(),v[0]-v[1:].mean(),
                        int(np.sum(v[1:]>=v[0]-1.e-10)),*(D[:,k] if domain=='macro' else ['',''])])
                for k,arm in enumerate(['personal','fixed','personal_minus_fixed']):
                    tab['likelihood'].append([t,j,domain,arm,[*h,h[0]-h[1]][k],*(G[:,k] if domain=='macro' else ['',''])])
    write(out,'assignment','data period domain metric observed permutation_mean difference ge99 low high',tab['assignment'])
    write(out,'likelihood','data period domain arm log_gain low high',tab['likelihood'])
if __name__=='__main__':
    for t in sys.argv[1:] or ed.domains:
        for d in ed.domains[t]:
            for j in (5,6):
                round_cooling.cool()
                analyze(t,d,j)
                gc.collect();torch.cuda.empty_cache()
    if not sys.argv[1:]:summary()
