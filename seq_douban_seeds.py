"""Summarise the fixed temporal Douban split. Never fit models or change evaluation candidates."""
from pathlib import Path
import json,re,hashlib
from collections import Counter
import numpy as np
from seq_itemcos import rank

D=['Book','Movie','Music']
M=['FedDCSR','LocalDCSR','FedContrastVAE','FairFRL']
SEEDS=[42,2026,2027]
inputs=Path('private/douban-seq')
runs=Path('private/daily')
out=Path('sequential')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def metrics(r):return 100*np.column_stack([1/r,r<=10,(r<=10)/np.log2(1+r)])
def means(rows):
    v=[a.mean(0) for a in rows]
    return {d:x.tolist() for d,x in zip(D+['avg'],v+[np.mean(v,0)])}
def ids(d,s):return np.array([int(l.split()[0]) for l in (inputs/d/(s+'_data.txt')).read_text().splitlines()])
def paired(rows,users):
    # Same multiplicity per account in all domains, even if the account has several test targets.
    allids,idx=np.unique(np.concatenate(users),return_inverse=True)
    acc=np.zeros((len(allids),len(D),4))
    domain=np.repeat(np.arange(len(D)),[len(u) for u in users])
    np.add.at(acc,(idx,domain),np.column_stack([np.concatenate(rows),np.ones(len(idx))]))
    rng=np.random.default_rng(42)
    boot=[]
    for _ in range(40):
        sample=acc[rng.integers(len(allids),size=(50,len(allids)))].sum(1)
        boot.append((sample[:,:,:3]/sample[:,:,3:]).mean(1))
    return np.column_stack((means(rows)['avg'],np.quantile(np.vstack(boot),[.025,.975],axis=0).T)).tolist()
def load(name,seed,users,manifest):
    path=runs/(name if seed==42 else f'{name}-{seed}')
    info=read(path/'run.json')
    assert info['exit']==0
    log=(path/'console.log').read_text(encoding='utf8',errors='replace')
    v=re.findall(r'Epoch\s*(\d+) Valid(?:ation)?:([\s\S]*?)(?=Epoch\s*\d+ Valid(?:ation)?:|\| Test:|Epoch 0 Test:|\Z)',log)
    info['best']=[int(k) for k,b in v if 'Validation score increased.' in b][-1]
    info['validation_mrr_pct']=[100*float(re.search(r'\| MRR: ([\d.]+)',b)[1]) for k,b in v]
    info['rounds']=len(v)
    vals=[]
    for d,u in zip(D,users):
        for f in ('train_data.txt','valid_data.txt','test_data.txt','test_neg.npy','valid_neg.npy'):
            assert hashlib.sha256((path/'src/data'/d/f).read_bytes()).hexdigest()==manifest[d]['sha256'][f]
        r=np.load(path/'src'/(d+'-test.npy')).ravel()
        assert len(r)==len(u)
        vals.append(metrics(r))
    info['test']=means(vals)
    return info,vals

def main():
    manifest=read(out/'data.json')['domains']
    users=[ids(d,'test') for d in D]
    presence=Counter(a for d in D for a in set(ids(d,'train')))
    shared=[np.array([presence[a]>1 for a in u]) for u in users]
    scores={}
    report={'columns':['MRR','HR@10','NDCG@10'],'unit':'percent','training_seeds':SEEDS,'data_seed':42,'runs':{},'summary':{},'paired':{},'other_training_domain':{}}
    for name in M:
        data=[load(name,s,users,manifest) for s in SEEDS]
        report['runs'][name]=[z[0] for z in data]
        scores[name]=[np.stack(x) for x in zip(*(z[1] for z in data))]
    local=[metrics(rank(inputs/d,j)) for j,d in enumerate(D)]
    scores['ItemCosine']=[x[None] for x in local]
    pop=[]
    for j,d in enumerate(D):
        f=inputs/d
        freq=np.bincount([int(i) for l in (f/'train_data.txt').read_text().splitlines() for i in l.split()[1:]])
        target=np.array([int(l.split()[-1]) for l in (f/'test_data.txt').read_text().splitlines()])
        v=freq+np.random.default_rng(420+j).random(len(freq))
        pop.append(metrics(1+(v[np.load(f/'test_neg.npy')]>v[target,None]).sum(1))[None])
    scores['Popularity']=pop
    for name,ds in scores.items():
        avg=np.mean([a.mean(1) for a in ds],0)
        r=report['summary'][name]=dict(mean=means([x.mean(0) for x in ds]),by_seed=avg.tolist())
        if len(avg)>1:
            r['sample_sd']=avg.std(0,ddof=1).tolist()
            r['minutes']=[a['seconds']/60 for a in report['runs'][name]]
        print(name,np.round(r['mean']['avg'],3),np.round(avg[:,0],3))
    for name in list(scores)[1:]:
        diff=[a-b for a,b in zip(scores['FedDCSR'],scores[name])]
        mean=[x.mean(0) for x in diff]
        report['paired']['FedDCSR - '+name]=dict(by_seed=np.mean([x.mean(1) for x in diff],0).tolist(),
            domains=means(mean),account_ci=paired(mean,users))
    for label,mask in [('yes',shared),('no',[~x for x in shared])]:
        r=report['other_training_domain'][label]=dict(n_by_domain=[int(x.sum()) for x in mask])
        diff=[(a-b)[:,m,:] for a,b,m in zip(scores['FedDCSR'],scores['LocalDCSR'],mask)]
        r['fed_minus_local_by_seed']=np.mean([x.mean(1) for x in diff],0).tolist()
        r['fed_minus_local_ci']=paired([x.mean(0) for x in diff],[u[m] for u,m in zip(users,mask)])
    (out/'douban-seeds.json').write_text(json.dumps(report,indent=2),encoding='utf8')
if __name__=='__main__':main()
