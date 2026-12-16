"""Run the October marketplace comparison using the same loader and evaluation as Douban."""
from pathlib import Path
import json
import sys
import numpy as np
from retail_raw import DOM,folder
from prepare_douban import groups,write_splits
from run_douban import run
from summarize_douban import main as report

METHODS=['smoke','LocalMF','FedMF','FedHCDR','LocalHCDR']

def core(data, ids, min_items, min_users):
    while True:
        n = len(ids)
        for name in DOM:
            rows = data[name]
            rows = rows[np.isin(rows[:,0],ids)]
            item, total = np.unique(rows[:,1],return_counts=True)
            rows = rows[np.isin(rows[:,1],item[total>=min_users])]
            data[name] = rows
            user, total = np.unique(rows[:,0],return_counts=True)
            ids = np.intersect1d(ids,user[total>=min_items])
        if len(ids)==n:
            return ids

def prepare():
    rng=np.random.default_rng(42)
    ids=np.load(folder/'shared.npy')
    data={}
    for name in DOM:
        rows=np.load(folder/(name+'.npy'),mmap_mode='r')
        data[name]=rows[np.isin(rows[:,0],ids)]
    ids=core(data,ids,5,3)
    stats=dict(seed=42,eligible=len(ids),domains={name:{} for name in DOM})
    print('joint core',len(ids),flush=True)
    ids=np.sort(rng.choice(ids,min(len(ids),2048),replace=False))
    known={}
    for name in DOM:
        x=data[name]
        x=x[np.isin(x[:,0],ids)]
        known[name]=x
        data[name]=np.vstack([np.column_stack((np.full(min(len(row),32),u),
                          rng.choice(row,min(len(row),32),replace=False)))
                          for u,row in zip(ids,groups(x),strict=True)])
    ids=core(data,ids,5,2)
    sizes=[len(np.unique(x[:,1])) for x in data.values()]
    print('users, item counts',len(ids),sizes,flush=True)
    if len(ids)<800 or min(sizes)<1000:
        raise ValueError('Insufficient overlap or catalogue for 999 negatives')
    private=folder/'retail_maps'
    private.mkdir(exist_ok=True)
    write_splits(ids,data,known,rng,stats,DOM,'EAC',Path('work/data'),private)
    Path('retail_stats.json').write_text(json.dumps(stats,indent=2))

if __name__=='__main__':
    for task in sys.argv[1:] or ['prepare',*METHODS,'report']:
        if task=='prepare':
            prepare()
        elif task=='report':
            report(DOM,METHODS,'商城','retail','商城行为实验.md')
        elif task in METHODS:
            run(task,DOM)
        else:
            raise ValueError(task)
