"""No fitting. Equal full-catalog z scores for local co-occurrence and frozen sequence models."""
import os,sys,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np,torch
from scipy.sparse import csr_matrix,diags
ROOT=Path.cwd()
scene=sys.argv[1]
raw,runs,domains={
    'douban':('douban-seq','daily',['Book','Movie','Music']),
    'shop':('shop-seq','shop-runs',['Electronics','Appliances','Computers']),
    'bank':('bank-seq','bank-runs',['Loan','Account'])}[scene]
src=ROOT/'private'/runs/'FedDCSR/src'
sys.path.insert(0,str(src))
os.chdir(src)
from local_graph import LocalGraph
from models.vgsan.disen_vgsan_model import DisenVGSAN
from models.contrastvae.contrastvae_model import ContrastVAE
torch.set_num_threads(2)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
args=SimpleNamespace(cuda=True,gpu='0',max_seq_len=16)
names=['FedDCSR','LocalDCSR','FedContrastVAE']
variants=names+['ItemCosine','Fed+Cos','Local+Cos','VAE+Cos']
def metric(r):
    return 100*np.column_stack([1/r,r<=10,(r<=10)/np.log2(1+r)])
def zscore(a):
    return (a-a.mean(1,keepdims=True))/np.maximum(1.e-9,a.std(1,keepdims=True))
def matrix(seqs,n):
    cols=np.concatenate(seqs)
    return csr_matrix((np.ones(len(cols)),cols,np.cumsum([0]+list(map(len,seqs)))),shape=(len(seqs),n))
@torch.no_grad()
def evaluate(j,d):
    folder=ROOT/'private'/raw/d
    n=int((folder/'num_items.txt').read_text())
    def read(s):return [list(map(int,l.split())) for l in (folder/(s+'_data.txt')).read_text().splitlines()]
    a=matrix([r[1:] for r in read('train')],n)
    norm=diags(1/np.sqrt(a.getnnz(axis=0)))
    sim=norm@(a.T@a)@norm
    sim.setdiag(0)
    rows=read('test')
    seq=[r[1:-1] for r in rows]
    h=matrix(seq,n)
    x=torch.as_tensor([[n]*(16-len(s))+s for s in seq])
    panels=np.column_stack(([r[-1] for r in rows],np.load(folder/'test_neg.npy')))
    tie=np.random.default_rng(420+j).permutation(n)
    models=[]
    check={}
    adj=LocalGraph(args,d,n).adj.cuda()
    for name in names:
        base=ROOT/'private'/runs/name/'src'
        file,=(base/'checkpoint').glob(f'domain_*/*/client{j}.pt')
        state=torch.load(file,map_location='cpu',weights_only=True,mmap=True)
        model=(ContrastVAE if name=='FedContrastVAE' else DisenVGSAN)(n,args)
        model.load_state_dict(state.get('model',state))
        model.cuda().eval()
        if name!='FedContrastVAE':model.graph_convolution(adj)
        models.append(model)
        check[name]=np.load(base/f'{d}-test.npy')
    ranks={k:[] for k in variants}
    for s in range(0,len(rows),256):
        sl=slice(s,s+256)
        c=panels[sl]
        local=(h[sl]@sim).toarray()
        y=[m(x[sl].cuda())[:,-1,:n].cpu().numpy().astype(np.float64) for m in models]
        v=zscore(local)
        for k,t in zip(variants,y+[local]+[zscore(a)+v for a in y]):
            vals=np.take_along_axis(t,c,axis=1)
            higher=vals>vals[:,0,None]
            if k=='ItemCosine':higher|=(vals==vals[:,0,None])&(tie[c]>tie[c[:,0,None]])
            ranks[k].extend(1+higher.sum(1))
    mismatch={k:int(np.count_nonzero(check[k]!=ranks[k])) for k in names}
    print(d,mismatch,flush=True)
    return [r[0] for r in rows],{k:metric(np.asarray(ranks[k])) for k in ranks},mismatch
data=[evaluate(j,d) for j,d in enumerate(domains)]
report={'columns':['MRR','HR10','NDCG10'],'unit':'percent','rank_mismatch_vs_training_log':{},'results':{}}
for d,(_,metrics,mis) in zip(domains,data):
    report['rank_mismatch_vs_training_log'][d]=mis
    report['results'][d]={k:v.mean(0).tolist() for k,v in metrics.items()}
avg={k:np.mean([a[k] for a in report['results'].values()],axis=0) for k in variants}
report['avg']={k:v.tolist() for k,v in avg.items()}
# Same resampled accounts for all contrasts and both domains of a shared user.
ids,ind=np.unique(np.concatenate([r[0] for r in data]),return_inverse=True)
ind=ind.ravel()
diff=[('Fed+Cos','FedDCSR'),('Fed+Cos','ItemCosine'),('Fed+Cos','Local+Cos'),('Fed+Cos','VAE+Cos')]
boot=np.zeros((2000,len(diff),3))
rng=np.random.default_rng(42)
for b in range(0,len(boot),50):
    w=np.zeros((50,len(ids)),np.int32)
    np.add.at(w,(np.arange(50)[:,None],rng.integers(len(ids),size=w.shape)),1)
    start=0
    for u,metrics,_ in data:
        sl=w[:,ind[start:start+len(u)]]
        start+=len(u)
        mat=np.column_stack([metrics[a]-metrics[c] for a,c in diff])
        boot[b:b+50]+=(sl@mat/sl.sum(1,keepdims=True)).reshape(50,len(diff),3)/len(data)
report['paired']={a+' - '+c:np.stack([avg[a]-avg[c],*np.quantile(boot[:,j],[.025,.975],axis=0)],axis=1).tolist() for j,(a,c) in enumerate(diff)}
print(scene,{k:np.round(v,3).tolist() for k,v in avg.items()},flush=True)
(ROOT/'bank'/('fusion-'+scene+'.json')).write_text(json.dumps(report,indent=2))
