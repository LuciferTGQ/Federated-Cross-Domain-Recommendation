"""Independent direct checkpoint evaluation. Use the original sampled test candidates and a shared pool."""
import gc,json,sys,pickle,torch,os,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
root=Path.cwd()
tag=sys.argv[1]
src=root/'private/sequence'/tag/'src'
sys.path.insert(0,str(src))
os.chdir(src)
from local_graph import LocalGraph
from models.vgsan.disen_vgsan_model import DisenVGSAN
from models.sasrec.sasrec_model import SASRec
if tag.startswith('FedContrastVAE'):from models.contrastvae.contrastvae_model import ContrastVAE
torch.set_num_threads(2)
args=SimpleNamespace(cuda=False,gpu='0',max_seq_len=16)
report={}
@torch.no_grad()
def evaluate(i,d):
    n=int(Path(f'data/{d}/num_items.txt').read_text())
    checkpoint,=Path('checkpoint').glob(f'domain_FKCB/*/client{i}.pt')
    if tag=='FairFRL_Fed-chunk':checkpoint=src/f'tested{i}.pt'
    state=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
    model=(SASRec if tag=='FedSASRec' else ContrastVAE if tag.startswith('FedContrastVAE') else DisenVGSAN)(n,args)
    model.load_state_dict(state.get('model',state))
    model.eval()
    if isinstance(model,DisenVGSAN):model.graph_convolution(LocalGraph(args,d,n).adj)
    outputs={}
    for label,base in [('own',src),('common',root/'private/sequence/FedSASRec/src')]:
        file,=(base/'data'/d/'prep_data').glob('*_test_data.pkl')
        x,y,neg=map(np.asarray,zip(*pickle.loads(file.read_bytes())))
        if label=='own':x0,y0=x,y
        assert np.array_equal(x,x0) and np.array_equal(y,y0)
        if label=='own':
            preds=[]
            for j in range(0,len(y),32):
                scores=model(torch.as_tensor(x[j:j+32],dtype=torch.long))[:,-1]
                preds.append(scores.numpy().copy())
            logits=np.concatenate(preds)
        ranks=1+(logits[np.arange(len(y))[:,None],neg]>logits[np.arange(len(y)),y][:,None]).sum(1)
        metric=[100*np.mean(x) for x in (1/ranks,ranks<=10,(ranks<=10)/np.log2(1+ranks))]
        outputs[label]=dict(n=len(y),metrics=metric,hash=hashlib.sha256(neg.tobytes()).hexdigest())
        np.save(src.parent/f'{d}-{label}-rank.npy',ranks)
    return outputs
for i,d in enumerate(['Food','Kitchen','Clothing','Beauty']):
    report[d]=evaluate(i,d)
    print(d,report[d],flush=True)
    gc.collect()
avg={k:np.mean([v[k]['metrics'] for v in report.values()],axis=0).tolist() for k in ['own','common']}
(root/'comparison'/f'{tag}-eval.json').write_text(json.dumps(dict(domains=report,avg=avg),indent=2))
print(avg)
