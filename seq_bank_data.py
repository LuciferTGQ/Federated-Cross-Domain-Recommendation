"""MYbank-CDR sample published by AMID. No item or user link inferred across domains."""
import csv,hashlib,json,collections,subprocess,sys
from pathlib import Path
import numpy as np

rev='086b9b335fef040f0188b1f75cf22b64ea247e84'
raw=Path('private/mybank')
raw.mkdir(parents=True,exist_ok=True)
out=Path('private/bank-seq')
out.mkdir(exist_ok=False)
Path('bank').mkdir(exist_ok=True)
report=dict(revision=rev,seed=42,input={},domains={})
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(tag):
    f=raw/f'loan_account_{tag}.csv'
    if not f.exists():
        subprocess.run(['curl.exe','-fsSL','--retry','2','-o',str(f),f'https://raw.githubusercontent.com/WujiangXu/AMID/{rev}/mybank_dataset/{f.name}'],check=True)
    with f.open() as fh:
        rows=[(int(r['user_id']),int(r['domain_id']),json.loads(r['seq_d1']),json.loads(r['seq_d2'])) for r in csv.DictReader(fh)]
    assert len(set(r[:2] for r in rows))==len(rows)
    report['input'][tag]=dict(sha256=sha(f),rows=len(rows),unique_users=len({r[0] for r in rows}),both=sum(bool(x and y) for u,k,x,y in rows))
    return rows
train,test=load('train100'),load('test')
test_users={r[0] for r in test}
users={r[0] for r in train}
report['excluded_train_accounts']=len(users&test_users)
users=sorted(users-test_users)
valid=set(np.random.default_rng(42).choice(users,len(users)//10,replace=False))
sets=[]
for j,d in enumerate(['Loan','Account']):
    root=out/d
    root.mkdir()
    # Retain only the designated target domain. Do not rely on secondary histories being synchronized.
    def select(source):return {r[0]:r[2+j] for r in source if r[1]==j}
    source=select(train)
    tr={u:list(dict.fromkeys(v))[-16:] for u,v in source.items() if u not in test_users and u not in valid}
    val={u:v for u,v in source.items() if u in valid}
    te=select(test)
    rec=report['domains'][d]=dict(raw_train=len(tr),raw_valid=len(val),raw_test=len(te))
    while True:
        counts=collections.Counter(i for v in tr.values() for i in v)
        filtered={u:[i for i in v if counts[i]>=5] for u,v in tr.items()}
        filtered={u:v for u,v in filtered.items() if len(v)>=4}
        if filtered==tr:break
        tr=filtered
    idx={i:k for k,i in enumerate(sorted(counts))}
    rec.update(items=len(idx),train_events=sum(map(len,tr.values())))
    sets.append((set(tr),set(idx)))
    (root/'num_items.txt').write_text(str(len(idx))+'\n')
    np.save(root/'items.npy',sorted(idx))
    for m,(tag,rows) in enumerate([('train',tr),('valid',val),('test',te)]):
        rng=np.random.default_rng(4300+j*10+m)
        neg=[]
        drop=collections.Counter()
        n=0
        with (root/(tag+'_data.txt')).open('w',newline='\n') as f:
            for u,v in sorted(rows.items()):
                if tag=='train':seq=[idx[i] for i in v]
                else:
                    y=v[-1]
                    if y in v[:-1]:drop['repeated']+=1;continue
                    if y not in idx:drop['unsupported']+=1;continue
                    seen=list(dict.fromkeys(idx[i] for i in v[:-1] if i in idx))
                    if len(seen)<2:drop['short']+=1;continue
                    seq=seen[-16:]+[idx[y]]
                    block=np.asarray(sorted(seen+[idx[y]]))
                    z=rng.choice(len(idx)-len(block),999,replace=False)
                    z=z+np.searchsorted(block-np.arange(len(block)),z,side='right')
                    assert not np.isin(z,block).any() and len(np.unique(z))==999
                    neg.append(z)
                assert len(set(seq))==len(seq)
                f.write('\t'.join(map(str,[u]+seq))+'\n')
                n+=1
        if tag!='train':
            np.save(root/(tag+'_neg.npy'),np.asarray(neg,dtype=np.int32))
            rec['excluded_'+tag]=dict(drop)
        rec[tag]=n
    print(d,rec,flush=True)
    rec['sha256']={f.name:sha(f) for f in root.iterdir()}
report['shared_target_train_users']=len(sets[0][0]&sets[1][0])
report['same_numeric_item_codes']=len(sets[0][1]&sets[1][1])
Path('bank/data.json').write_text(json.dumps(report,indent=2))
