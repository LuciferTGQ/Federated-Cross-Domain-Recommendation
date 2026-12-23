"""Two extra Amazon training seeds in an isolated folder, using the original localStream trainer."""
from route import *
import hcdr_seq as hc
assert corp=='amazon3'
target=cache/'models'
target.mkdir(exist_ok=True)
torch.manual_seed(17)
uid,_=hc.data_all()
sets=[hc.build(uid,d) for d in dom]
hc.out=target
report={}
for s in [2026,2027]:
    hc.train('localStream',s,sets,len(uid))
    name=f'localStream{s}'
    results=json.loads((target/name/'done.json').read_text())
    z=np.load(target/name/'valid.npz')
    for kind in ('unordered','direction'):
        grid=[0,.25,.5,1,2,4]
        val=[np.mean([metrics(rank(z[d]+a*np.load(out/(d+'_valid_'+kind+'.npy'))))[0] for d in dom]) for a in grid]
        results[kind]=dict(alpha=grid[np.argmax(val)],curve=val)
    report[name]=results
(export/'amazon3_training.json').write_text(json.dumps(report,indent=1))
