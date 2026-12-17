"""ML-100K, upstream training, compare local and aggregated items at validation-selected rounds."""
from pathlib import Path
import os,sys,json,time,hashlib,shutil,random,subprocess,warnings
import numpy as np
import torch
seed=int(sys.argv[1]) if len(sys.argv)>1 else 42
root=Path('private/IJCAI-23-PFedRec').resolve()
out=Path('private')/f'pf-{seed}'
out.mkdir(exist_ok=False)
sys.path[:0]=[str(Path('private/pflibs').resolve()),str(out.resolve())]
import pandas as pd
for module in ['data','engine','mlp','utils','metrics']:
    code=(root/(module+'.py')).read_text(encoding='utf8')
    code=code.replace('from tensorboardX import SummaryWriter','').replace('.cuda()', '.cpu()')
    code=code.replace("ratings['rating'][ratings['rating'] > 0]", "ratings.loc[ratings['rating'] > 0, 'rating']")
    code=code.replace("random.sample(x,", "random.sample(tuple(x),")
    code=code.replace("lambda x: self.item_pool - x","lambda x: tuple(self.item_pool - x)")
    (out/(module+'.py')).write_text(code,encoding='utf8')
from mlp import MLPEngine
from data import SampleGenerator
torch.set_num_threads(1)
torch.manual_seed(seed)
np.random.seed(seed)
cfg=dict(use_cuda=False,device_id=0,dataset='ml-100k',num_users=943,num_items=1682,latent_dim=32,clients_sample_ratio=1.,clients_sample_num=0,lr_eta=80,lr=.1,l2_regularization=0.,num_negative=4,batch_size=256,num_round=100,local_epoch=1,optimizer='sgd')
engine=MLPEngine(cfg)
file=root/'data/ml-100k/ratings.dat'
rating=pd.read_csv(file,header=None,names=['uid','mid','rating','timestamp'])
for raw,idx in [('uid','userId'),('mid','itemId')]:
    rating[idx]=pd.factorize(rating[raw],sort=False)[0]
sampler=SampleGenerator(rating[['userId','itemId','rating','timestamp']])
def candidates(data):
    return torch.cat((data[1][:,None],data[3].reshape(943,99)),1)
valid,test=map(candidates,(sampler.validate_data,sampler.test_data))
# The original metrics concatenate negatives before positives and resolve ties by first occurrence.
@torch.no_grad()
def evaluate(state,cand):
    w,b,v=state
    items=v[torch.arange(len(w))[:,None],cand] if v.ndim==3 else v[cand]
    scores=torch.bmm(items,w[:,:,None]).squeeze(-1).add(b).sigmoid()
    ranks=1+(scores[:,1:]>=scores[:,:1]).sum(1)
    r=ranks.double()
    return [100*z.mean().item() for z in ((r<=10).double(),(r<=10)/torch.log2(1+r),1/r)],ranks
start=time.time()
report=dict(seed=seed,python_sample_seed=0,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),config=cfg,commit=subprocess.check_output(['git','-C',root,'rev-parse','HEAD'],text=True).strip(),rows=[len(sampler.train_ratings),len(valid),len(test)],history=[],best={},test={})
best={}
for rnd in range(100):
    train=sampler.store_all_train_data(4)
    engine.fed_train_a_round(train,rnd)
    clients=[engine.client_model_params[u] for u in range(943)]
    w=torch.cat([p['affine_output.weight'] for p in clients])
    b=torch.stack([p['affine_output.bias'] for p in clients])
    shared=engine.server_model_param['embedding_item.weight']
    scores={}
    for label in ('shared','personal'):
        v=shared if label=='shared' else torch.stack([p['embedding_item.weight'] for p in clients])
        scores[label]=evaluate((w,b,v),valid)[0]
        if label not in best or scores[label][0]>=best[label][0]:
            best[label]=scores[label]
            report['best'][label]=rnd+1
            torch.save((w,b,v),out/(label+'.pt'))
        del v
    report['history'].append(scores)
    print(rnd+1,round(time.time()-start,2),scores,flush=True)
    (out/'progress.json').write_text(json.dumps(report))
for label in best:
    report['test'][label],ranks=evaluate(torch.load(out/(label+'.pt'),weights_only=True),test)
    np.save(out/(label+'.npy'),ranks.numpy())
report.update(seconds=time.time()-start)
(Path('comparison')/f'pf-{seed}.json').write_text(json.dumps(report,indent=2))
print(report['test'])
