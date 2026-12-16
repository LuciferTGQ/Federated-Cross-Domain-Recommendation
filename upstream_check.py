"""One genuine upstream Server/Client pass on 16 real Douban users, validation only."""
import sys,json
from pathlib import Path
from types import SimpleNamespace
import torch
import numpy as np
from study_data import SCENES,path,candidates,train_matrix
sys.path.insert(0,str(Path('../FedGCDR-official').resolve()))
from model.fedgcdr.party import Server,Client
from model.fedgcdr.model import MLP
torch.set_num_threads(2)
torch.manual_seed(42)
np.random.seed(42)
domains=SCENES['BMM']
args=SimpleNamespace(num_users=16,num_domain=3,embedding_size=8,device='cpu',local_epoch=3,
                     lr_mf=.01,lr_gat=.01,delta=1e-5,eps=8,dp=False,user_batch=16)
matrices=[train_matrix(path('BMM',name)) for name in domains]
counts=[x.shape[1] for x in matrices]
users=list(range(16))
mapping=[dict.fromkeys(domains,u) for u in users]
clients=[Client(u,[x[u].indices.tolist() for x in matrices],counts,0,domains,args) for u in users]
servers=[]
for k,d in enumerate(domains):
    c=candidates('BMM',d,'valid')[:16]
    eval_rows=[[u,int(i)] for u in users for i in np.r_[c[u,1:100],c[u,0]]]
    server=Server(k,d,counts[k],clients,users,eval_rows,mapping,args)
    server.kt_stage()
    servers.append(server)
t=servers[0]
t.mlp=[MLP(8) for _ in domains]
before=t.domain_attention.clone()
t.kt_stage(True)
t.U=t.user_embedding_with_attention.clone()
t.mf_train()
assert torch.isfinite(t.U).all() and torch.isfinite(t.V).all()
result=dict(users=16,stage='upstream single batch validation only',
            domain_attention_change=float((t.domain_attention-before).abs().max()),
            evaluation_finite=bool(np.isfinite(t.test_mf(1)).all()))
Path('study/upstream_check.json').write_text(json.dumps(result,indent=2))
print(result)
