"""Old BMM only: hold histories, graph dimensions and all negative draws fixed."""
import sys,shutil,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import douban_choice as exp
original=Path('private/hcdr-v2').resolve()
target=Path('private/bmm-stability').resolve()
out=Path('bmm_stability')
domains=['Book','Movie','Music']
splits=[42,2026,2027,2028]
views=[17,71,137]
def folder(s):return original if s==42 else target/str(s)
def dataset(s,d):return folder(s)/'src'/'data'/(d+'_BMM')
def build(s):
    assert s!=42
    dest=folder(s)/'src'
    if (folder(s)/'ready.json').exists():return
    shutil.copytree(original/'src',dest,ignore=shutil.ignore_patterns('data','__pycache__','log','checkpoint','pic'),dirs_exist_ok=True)
    rng=np.random.default_rng(s)
    meta={}
    for d in domains:
        src=dataset(42,d)
        dst=dataset(s,d)
        dst.mkdir(parents=True,exist_ok=True)
        for name in ('num_items.txt','num_users.txt','train_neg.npy','valid_neg.npy','test_neg.npy','other.npy'):
            shutil.copyfile(src/name,dst/name)
        a,b,c=[np.loadtxt(src/(name+'_data.txt'),dtype=np.int32) for name in ('train','valid','test')]
        n=len(b)
        assert np.array_equal(b[:,0],np.arange(n)) and np.array_equal(c[:,0],b[:,0])
        original_pairs=np.vstack([a,b,c])
        count=np.bincount(original_pairs[:,1])
        starts=np.r_[0,np.cumsum(np.bincount(a[:,0]))]
        for u in rng.permutation(n):
            sub=a[starts[u]:starts[u+1],1]
            row=np.r_[sub,b[u,1],c[u,1]]
            v,t=rng.choice(row[count[row]>1],2,replace=False)
            count[[v,t]]-=1
            # Preserve the order of retained train items and fill vacated slots with old hold-outs.
            sub[(sub==v)|(sub==t)]=[x for x in row[-2:] if x!=v and x!=t]
            b[u,1],c[u,1]=v,t
        assert count.min()>=1 and set(map(tuple,original_pairs))==set(map(tuple,np.vstack([a,b,c])))
        meta[d]=dict(train=len(a),users=n,items=len(count),min_support=int(count.min()),hashes={})
        for k,v in zip(('train','valid','test'),(a,b,c)):
            p=dst/(k+'_data.txt')
            np.savetxt(p,v,fmt='%d',delimiter='\t')
            meta[d]['hashes'][k]=hashlib.sha256(p.read_bytes()).hexdigest()
    (folder(s)/'ready.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':
    for s in splits[1:]:build(s)
    for s in splits[1:]:
        exp.base=folder(s)
        exp.code=exp.base/'src'
        exp.dom=domains
        print('split',s,flush=True)
        print(exp.one('D','original',42,screen=True),flush=True)
