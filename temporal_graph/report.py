"""Aggregate only. Shared bootstrap weights for the same user in every domain."""
from sequence import *
import hashlib
from collections import defaultdict
sys.path.insert(0,'.')
from seq_itemcos import rank as item_rank
seeds=[42,2026,2027]
ref=Path('private/shop-runs' if shop else 'private/daily')
ds=[np.load(out/(d+'test.npz')) for d in dom]
uid,idx=np.unique(np.concatenate([p['users'] for p in ds]),return_inverse=True)
di=np.concatenate([np.full(len(p['users']),j) for j,p in enumerate(ds)])
overlap=np.concatenate([p['overlap'] for p in ds])
def metrics(r):
    return 100*np.column_stack((1/r,r<=10,(r<=10)/np.log2(1+r)))
def macro(z,keep=None):
    if keep is None:keep=np.ones(len(z),bool)
    return np.array([z[keep&(di==j)].mean(0) for j in range(3)])
def paired(x):
    z=np.zeros((len(uid),3,4))
    z[idx,di,:3]=x;z[idx,di,3]=1.
    rng=np.random.default_rng(1701)
    ans=[]
    for _ in range(80):
        a=z[rng.integers(len(uid),size=(25,len(uid)))].sum(1)
        ans.extend((a[:,:,:3]/a[:,:,3:]).mean(1))
    return np.percentile(ans,[2.5,97.5],axis=0).tolist()
rr=defaultdict(list); runs={}
def log(k,rs):rr[k].append(metrics(np.concatenate(rs)))
for seed in seeds:
    for kind in ('fed','local','pool','dual','noedge','personal','isolated'):
        name=kind+str(seed)
        path=out/name
        run=json.loads((path/'done.json').read_text())
        combo=json.loads((path/'combo.json').read_text())
        runs[name]={k:run[k] for k in ('best','seconds','peakMB','valid')}
        runs[name].update({k:combo[k] for k in ('local_coeff','cross_coeff','val_graph','val_full')})
        for k in ('sequence','graph','aligned','shuffled'):
            with np.load(path/(k+'-ranks.npz')) as f:log(kind+'_'+k,[f[d] for d in dom])
        if kind in ('fed','dual'):
            with np.load(path/'controls.npz') as f:
                for key in f.files:
                    if key.endswith('0'):log(kind+'_'+key[:-1],[f[key[:-1]+str(i)] for i in range(3)])
    if shop and seed!=42:continue
    for name in ('FedDCSR','LocalDCSR','FairFRL','FedContrastVAE'):
        code=ref/(name+('' if seed==42 else '-'+str(seed)))/'src'
        for d in dom:
            for fn in ['train_data.txt','valid_data.txt','test_data.txt','valid_neg.npy','test_neg.npy']:
                assert (root/d/fn).read_bytes()==(code/'data'/d/fn).read_bytes()
        log(name,[np.load(code/(d+'-test.npy')).ravel() for d in dom])
log('itemcos',[item_rank(root/d,i) for i,d in enumerate(dom)])
def tie_stats(s):
    g=(s[:,1:]>s[:,:1]).sum(1)
    t=1+(s[:,1:]==s[:,:1]).sum(1)
    p=np.vstack([np.zeros(3),np.cumsum(metrics(np.arange(1,s.shape[1]+1)),0)])
    return (p[g+t]-p[g])/t[:,None]
rr['graph_only']=[np.concatenate([tie_stats(p['graph']) for p in ds])]
summary={};arr={}
for k,v in rr.items():
    a=arr[k]=np.mean(v,axis=0)
    m=macro(a)
    summary[k]=dict(by_seed=[macro(x).mean(0).tolist() for x in v],mean=m.mean(0).tolist(),domains=m.tolist(),overlap=macro(a,overlap).mean(0).tolist(),single=macro(a,~overlap).mean(0).tolist())
    if k in ('fed_sequence','local_sequence','dual_sequence','local_graph','dual_full','dual_graph','dual_reverse','pool_graph','fed_full','FedDCSR','FairFRL','itemcos','graph_only','dual_match_noedge'): print(k,m.mean(0).round(3),m[:,0].round(3))
assert np.allclose(arr['dual_full'],arr['dual_aligned'])
diff={}
for k in ['FedDCSR','FairFRL','dual_local_prior','dual_shuffled','dual_no_comm','dual_reverse','dual_match_noedge','dual_match_fed','dual_match_personal','local_graph','pool_graph','graph_only','fed_full']:
    z=(rr['dual_full'][0] if shop and k in ('FedDCSR','FairFRL') else arr['dual_full'])-arr[k]
    diff[k]=dict(avg=macro(z).mean(0).tolist(),paired95=paired(z),by_domain=macro(z).tolist(),overlap=macro(z,overlap).mean(0).tolist())
    print('vs',k,round(diff[k]['avg'][0],3),np.array(diff[k]['paired95'])[:,0].round(3),flush=True)
res=dict(archive_comparison='seed 42 only' if shop else '3 seeds',domains=dom,seeds=seeds,metrics=['MRR','HR@10','NDCG@10'],scale='%',n=len(di),shared_n=int(sum(overlap)),runs=runs,results=summary,full_minus=diff)
Path('temporal_graph/'+('shop' if shop else 'douban')+'.json').write_text(json.dumps(res,indent=1))
