"""Replay training batch order offline. No checkpoint loading, optimization or test labels."""
import numpy as np,random,json,itertools
from pathlib import Path
def batch(ids,seq,rng):
    idx=list(range(len(seq)))
    rng.shuffle(idx)
    idx+=idx[:(-len(idx))%256]
    lens=np.asarray([len(a)-1 for a in seq])[idx].reshape(-1,256)
    return np.asarray(ids)[idx][-256:],np.arange(16)[None,None,:]>=16-lens[:,:,None]
def audit(path,domains,aligned=False):
    g=random.Random(42)
    ds={}
    for d in domains:
        rows=[[int(i) for i in row.split()] for row in (path/d/'train_data.txt').read_text().splitlines()]
        seq=[r[1:] for r in rows]
        for x in seq:g.shuffle(x[:-1])
        ds[d]=([r[0] for r in rows],seq)
    batches={d:batch(*ds[d],g) for d in domains}
    shared=np.logical_or.reduce([v[1][-1] for v in batches.values()])
    metrics={}
    for d,(ids,m) in batches.items():
        used=np.logical_and.accumulate(np.concatenate([m]*3),axis=0)&shared
        ideal=np.concatenate([m]*3)&shared
        metrics[d]=dict(batches=len(m),contributing_rows=256,total_rows=len(ds[d][0]),
            first_epoch_final_retained=float(used[len(m)-1].sum()/shared.sum()),
            available_fraction_of_fresh_mask=float(used.sum()/ideal.sum()),
            mean_history=float(m.mean()*16))
    result=dict(domains=metrics,active_global_slots=int(shared.sum()))
    if aligned:
        result['same_id_slots_in_last_batch']={a+'-'+b:int((batches[a][0]==batches[b][0]).sum()) for a,b in itertools.combinations(domains,2)}
    return result
results=dict(douban=audit(Path('private/douban-seq'),['Book','Movie','Music'],True),amazon=audit(Path('private/seq'),['Food','Kitchen','Clothing','Beauty']))
Path('sequential/mask.json').write_text(json.dumps(results,indent=2))
print(results)
