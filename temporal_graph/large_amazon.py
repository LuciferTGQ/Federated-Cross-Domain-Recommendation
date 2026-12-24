"""Build a second day-sequential panel from UCSD 2018. No old pilot accounts."""
from pathlib import Path
import json, hashlib, zlib, sys, gc
from collections import Counter, defaultdict
from contextlib import ExitStack
A=16801 # 2016-01-01 UTC
B=17167 # 2017-01-01 UTC
root=Path('private/amazon-expanded')
root.mkdir(exist_ok=True)
meta=json.loads(Path('temporal_graph/amazon3_manifest.json').read_text())['domains']
exclude=set(Path('private/amazon-chronological/uids').read_bytes().splitlines())
def prepare(d):
    p=root/d;p.mkdir(exist_ok=True)
    if (p/'source.json').exists():return
    manifest=p/'shards.json'
    if not manifest.exists():
        checksum=hashlib.sha256()
        n=0
        with ExitStack() as stack:
            files=[stack.enter_context((p/f'{j}.raw').open('wb',buffering=65536)) for j in range(192)]
            tail=b''
            for f in sorted((Path('private/raw')/d).iterdir(),key=lambda f:int(f.name)):
                data=f.read_bytes();checksum.update(data)
                buf,tail=(tail+data).rsplit(b'\n',1)
                rows=buf.splitlines()
                n+=len(rows)
                for r in rows:
                    u=r.split(b',',2)[1]
                    if u not in exclude:files[zlib.crc32(u)%192].write(r+b'\n')
            if tail:
                n+=1;u=tail.split(b',',2)[1]
                if u not in exclude:files[zlib.crc32(u)%192].write(tail+b'\n')
        assert meta[d]['source_sha256']==checksum.hexdigest()
        manifest.write_text(json.dumps(dict(original=n,sha256=checksum.hexdigest())))
        print(d,'partitioned',n,flush=True)
    cnt=0
    with (p/'eligible.tsv').open('wb') as out:
        for j in range(192):
            data=defaultdict(dict)
            with (p/f'{j}.raw').open('rb') as f:
                for r in f:
                    i,u,_,t=r.split(b',');day=int(t)//86400
                    row=data[u]
                    if day<row.get(i,10**9):row[i]=day
            for u,h in data.items():
                if len(h)<5 or len({t for t in h.values() if t<A})<5:continue
                cnt+=1
                out.write(u+b'\t'+b' '.join(i+b':'+str(t).encode() for i,t in h.items())+b'\n')
            del data
    audit=json.loads(manifest.read_text());audit['eligible']=cnt
    (p/'source.json').write_text(json.dumps(audit))
    print(d,'eligible',cnt,flush=True)
if __name__=='__main__' and 'prepare' in sys.argv:
    for d in ['CDs_and_Vinyl','Movies_and_TV','Books']:prepare(d)

# Subsample entirely within the training period; preserve all multi-domain accounts if feasible.
def users(d):
    with (root/d/'eligible.tsv').open('rb') as f:
        for line in f:yield line.split(b'\t',1)[0]
def select():
    names=list(meta)
    pools={d:set(users(d)) for d in names}
    shared=set().union(*(pools[d]&pools[e] for j,d in enumerate(names) for e in names[:j]))
    sample={d:set(sorted(pool,key=lambda u:(u not in shared,hashlib.sha256(b'42-'+u).digest()))[:60000]) for d,pool in pools.items()}
    union=sorted(set.union(*sample.values()))
    assert not set(union)&exclude
    (root/'uids').write_bytes(b'\n'.join(union))
    print('union, multi-domain accounts',len(union),len(shared),flush=True)
    return sample,{k:j for j,k in enumerate(union)}
def source(d,choice,ids):
    with (root/d/'eligible.tsv').open('rb') as f:
        for line in f:
            u,tail=line.rstrip().split(b'\t')
            if u not in choice:continue
            values=[t.rsplit(b':',1) for t in tail.split()]
            daily={}
            for i,t in sorted(values,key=lambda v:hashlib.sha256(b'42/'+u+b'/'+v[0]).digest()):
                daily.setdefault(int(t),i)
            yield ids[u],sorted(daily.items()),[i for i,_ in values]
def build(d,choice,ids):
    import numpy as np
    folder=root/d
    training={k:[(t,i) for t,i in h if t<A][-32:] for k,h,_ in source(d,choice,ids)}
    while True:
        cnt=Counter(i for h in training.values() for t,i in h)
        small={u:[(t,i) for t,i in h if cnt[i]>=3] for u,h in training.items()}
        small={u:h for u,h in small.items() if len(h)>=3}
        if sum(map(len,small.values()))==sum(map(len,training.values())):break
        training=small
    del small
    catalog=sorted(cnt)
    imap={i:j for j,i in enumerate(catalog)}
    n=len(imap)
    (folder/'catalog').write_bytes(b'\n'.join(catalog))
    (folder/'num_items.txt').write_text(str(n)+'\n')
    stats=json.loads((folder/'source.json').read_text())
    stats['source_sha256']=stats['sha256']
    stats.update(selected=len(choice),train=len(training),items=n,events=sum(map(len,training.values())))
    import itertools
    rec={k:[] for k in ['train','valid','test','validKnown','testKnown']}
    rejected=Counter()
    for u,seq,known in source(d,choice,ids):
        if u not in training:continue
        h=[(t,imap[i]) for t,i in training[u]]
        rec['train'].append((u,h,None))
        block=None
        for j,(p,left,right) in enumerate([('valid',A,B),('test',B,10**9)]):
            future=[(t,i) for t,i in seq if left<=t<right]
            if not future:continue
            mapped=[(t,imap[i]) for t,i in future if i in imap]
            if future[0][1] not in imap:rejected[p]+=1
            if mapped:
                if block is None:block=np.array(sorted(imap[i] for i in known if i in imap))
                rng=np.random.default_rng([42,j,u])
                neg=rng.choice(n-len(block),999,replace=False)
                neg+=np.searchsorted(block-np.arange(len(block)),neg,side='right')
                assert not np.isin(neg,block).any() and mapped[0][0]>h[-1][0] and mapped[0][1] not in [i for t,i in h]
                row=(u,h[-32:]+mapped[:1],neg.astype('i'))
                rec[p+'Known'].append(row)
                if future[0][1] in imap:rec[p].append(row)
            h=h+mapped
    tests={}
    files=['catalog','num_items.txt']
    for key,records in rec.items():
        records.sort(key=lambda a:a[0])
        stats[key]=len(records)
        if key!='train':
            tests[key]=set(r[0] for r in records)
            files.append(key+'_neg.npy')
            np.save(folder/files[-1],np.stack([r[2] for r in records]))
        files.extend([key+'_data.txt',key+'_days.json'])
        with (folder/files[-2]).open('w',newline='\n') as f:
            for u,h,_ in records:f.write(str(u)+'\t'+'\t'.join(str(i) for t,i in h)+'\n')
        (folder/files[-1]).write_text(json.dumps([[t for t,i in h] for _,h,_ in records]))
    stats['excluded']=dict(rejected)
    stats['sha256']={k:hashlib.sha256((folder/k).read_bytes()).hexdigest() for k in files}
    print(d,stats['train'],stats['events'],stats['items'],stats['test'],stats['testKnown'],stats['excluded'],flush=True)
    return stats,set(training),tests
if __name__=='__main__' and 'build' in sys.argv:
    choices,ids=select()
    training={};tests={}
    report=dict(seed=42,startValid=A,startTest=B,removedPilot=len(exclude),domains={})
    for d in meta:
        report['domains'][d],training[d],tests[d]=build(d,choices[d],ids);gc.collect()
    for d in meta:
        others=set.union(*(s for k,s in training.items() if k!=d))
        report['domains'][d]['aligned']={k:len(v&others) for k,v in tests[d].items()}
    report['shared3']=len(set.intersection(*training.values()))
    report['trainUnion']=len(set.union(*training.values()))
    report['testUnion']=len(set.union(*(v['test'] for v in tests.values())))
    Path('temporal_graph/flow').mkdir(exist_ok=True)
    Path('temporal_graph/flow/expanded.json').write_text(json.dumps(report,indent=1))
