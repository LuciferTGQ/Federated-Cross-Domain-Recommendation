"""Catalog coverage audit only. No training or replacement of an original target.

Run at repo root. Each numerator counts user-domain queries (not distinct items).
The wider untruncated pools only inform catalog construction. No target item or
post-cut event is used to pick the catalog. The first recommendation date is
2017-01-01, and the later checks use 2018-01-01 for 2017 returnees.
"""
from collections import Counter, defaultdict
from pathlib import Path
import gc, hashlib, heapq, json, time

A, B, C = 16801, 17167, 17532
folder = Path('private/amazon-expanded')
dst = Path('private/coverage')
stats = json.loads(Path('temporal_graph/flow/expanded.json').read_text())['domains']
# Number of distinct eligible accounts in each domain is below 2**20.
BITS = 20
MASK = (1 << BITS) - 1
def count(x, j=0):
    if j == 0:
        return x & MASK
    return (x & MASK) + ((x >> BITS) & MASK) + ((x >> (2*BITS)) if j==2 else 0)

def select():
    # Reconstruct the old selection within the already frozen union, never rewrite uids.
    users=(folder/'uids').read_bytes().splitlines()
    union=set(users)
    pools={}
    for d in stats:
        with (folder/d/'eligible.tsv').open('rb') as f:
            pools[d]=union.intersection(row.split(b'\t',1)[0] for row in f)
    multi={u for u in users if sum(u in v for v in pools.values())>1}
    selected={d:set(sorted(v,key=lambda u:(u not in multi,hashlib.sha256(b'42-'+u).digest()))[:60000]) for d,v in pools.items()}
    for d in stats:assert len(selected[d])==stats[d]['selected']
    return users,selected

def histories(d,users,selected):
    p=folder/d
    active={users[int(row.split()[0])] for row in (p/'train_data.txt').read_bytes().splitlines()}
    assert active<=selected
    catalog=(p/'catalog').read_bytes().splitlines()
    old={users[int(row.split()[0])]:catalog[int(row.split()[-1])] for row in (p/'test_data.txt').read_bytes().splitlines()}
    import numpy as np
    h5=np.load(Path('private/personal/expanded')/(d+'5')/'hist.npz')
    prev5={users[u]:catalog[i] for u,i in zip(h5['uid'][h5['q']],h5['c'][:,0])}
    assert json.loads((p/'source.json').read_text())['eligible'] <= MASK
    # Track numbers of distinct users by time bucket via compact counters.
    eligible,chosen,final=Counter(),Counter(),Counter()
    daily,tail=Counter(),Counter()
    first,later={},{}
    with (p/'eligible.tsv').open('rb') as f:
        for line in f:
            u,history=line.rstrip().split(b'\t')
            chosen_user=u in selected
            keep=u in active
            byday={}
            for token in history.split():
                i,date=token.rsplit(b':',1)
                t=int(date)
                if t<C:
                    inc=1 << (BITS*((t>=A)+(t>=B)))
                    eligible[i]+=inc
                    if chosen_user:chosen[i]+=inc
                    if keep:final[i]+=inc
                if keep:
                    # The lowest hash in a day wins, exactly as in large_amazon.source.
                    key=hashlib.sha256(b'42/'+u+b'/'+i).digest()
                    if t not in byday or key<byday[t][0]:byday[t]=(key,i)
            if keep:
                days=sorted(byday)
                train=[byday[t][1] for t in days if t<A]
                daily.update(train);tail.update(train[-32:])
                t1=next((t for t in days if t>=B),None)
                if t1 is not None:
                    first[u]=byday[t1][1]
                    t2=next((t for t in days if t>=C),None)
                    if t1<C and t2 is not None:later[u]=byday[t2][1]
    frozen=set(catalog)
    assert {k for k,v in tail.items() if v>=3} == frozen
    assert {u:i for u,i in first.items() if i in frozen} == old
    assert {u:i for u,i in later.items() if i in frozen} == prev5
    assert len(first)==len(old)+stats[d]['excluded']['test']
    assert len(later)==int(h5['total'])
    return [Counter(first.values()),Counter(later.values())],frozen,eligible,chosen,final,daily,tail

def first_days(d,targets):
    # The full raw corpus including pilot users is used only for the upper bound.
    days={i:10**9 for i in targets}
    buf=b''
    size=0
    for path in sorted((Path('private/raw')/d).iterdir(),key=lambda x:int(x.name)):
        rows=(buf+path.read_bytes()).split(b'\n');buf=rows.pop()
        size+=len(rows)
        for r in rows:
            key=r.split(b',',1)[0]
            if key in days:
                t=int(r.rsplit(b',',1)[1])//86400
                if t<days[key]:days[key]=t
    if buf:
        size+=1
        key=buf.split(b',',1)[0]
        if key in days:days[key]=min(days[key],int(buf.rsplit(b',',1)[1])//86400)
    assert size==stats[d]['original'] and max(days.values())<10**9
    return days

def audit(d,users,selected):
    t0=time.time()
    queries,old,eligible,chosen,final,daily,tail=histories(d,users,selected)
    print(d,'support reconstructed',round(time.time()-t0,1),flush=True)
    seen=first_days(d,set(queries[0])|set(queries[1]))
    print(d,'raw scan',round(time.time()-t0,1),flush=True)
    def reason(i,cut):
        if i in old:return 'retained'
        if seen[i]>=cut:return 'unseen_at_forecast'
        if seen[i]>=A:return 'debut_after_training_before_forecast'
        if count(eligible[i])==0:return 'not_in_eligible'
        if count(chosen[i])==0:return 'not_in_initial_selection'
        if count(final[i])==0:return 'removed_accounts_only'
        if count(final[i])<3:return 'below_three_distinct_users'
        if daily[i]<3:return 'same_day_collapse'
        if tail[i]<3:return 'last32_truncation'
        raise ValueError('unexpected catalog discrepancy')
    windows=[]
    for j,q in enumerate(queries,1):
        cut=B if j==1 else C
        parts=Counter()
        for i,n in q.items():parts[reason(i,cut)]+=n
        table={}
        def add(name,n,hits):
            table[name]=dict(items=n,hits=hits,coverage=round(100*hits/sum(q.values()),4))
        add('frozen',len(old),sum(n for i,n in q.items() if i in old))
        for name,z,k in [('tail2',tail,2),('daily3',daily,3),('tail1',tail,1)]:
            add(name,sum(v>=k for v in z.values()),sum(n for i,n in q.items() if z[i]>=k))
        for version,pos in [('train',0),('rolling',j)]:
            for frame,z in [('same_users',final),('selected',chosen),('eligible',eligible)]:
                levels=Counter()
                for v in z.values():levels[min(3,count(v,pos))]+=1
                for k in [1,2,3]:
                    add(f'{version}_{frame}_{k}',sum(n for m,n in levels.items() if m>=k),
                        sum(n for i,n in q.items() if count(z[i],pos)>=k))
                # Same-user expansion and auxiliary active pool expansion are separate.
                # Fill unused catalog budget by pre-cut user support. Ties use seeded hash.
                if frame=='selected':continue
                limit=len(old)
                pool=((count(v,pos),hashlib.sha256(b'42-'+i).digest(),i)
                      for i,v in z.items() if i not in old and count(v,pos)>=3)
                extra=heapq.nlargest(limit,pool)
                for fraction in [.5,1]:
                    items=old.union(i for _,_,i in extra[:int(limit*fraction)])
                    add(f'{version}_{frame}_budget{1+fraction:.1f}',len(items),
                        sum(n for i,n in q.items() if i in items))
        windows.append(dict(year=2016+j,total=sum(q.values()),reasons=dict(parts),catalogs=table))
        print(d,2016+j,'n',sum(q.values()),dict(parts),round(time.time()-t0,1),flush=True)
    return dict(windows=windows,seconds=round(time.time()-t0,1))

def main():
    t0=time.time()
    dst.mkdir(exist_ok=True,parents=True)
    users,selection=select()
    data={}
    for d in stats:
        data[d]=audit(d,users,selection[d])
        (dst/f'catalog_{d}.json').write_text(json.dumps(data[d],indent=2))
        gc.collect()
    totals=[]
    for j in [0,1]:
        windows=[z['windows'][j] for z in data.values()]
        n=sum(r['total'] for r in windows)
        why=sum((Counter(r['reasons']) for r in windows),Counter())
        table={}
        for k in windows[0]['catalogs']:
            a=[w['catalogs'][k] for w in windows]
            hits=sum(x['hits'] for x in a)
            table[k]=dict(items=sum(x['items'] for x in a),hits=hits,coverage=round(100*hits/n,4))
        totals.append(dict(year=2017+j,total=n,reasons=dict(why),catalogs=table))
        print(j,n,why,flush=True)
        print({k:v['coverage'] for k,v in table.items()},flush=True)
    sec=round(time.time()-t0,1)
    (dst/'catalog_summary.json').write_text(json.dumps(dict(domains=data,totals=totals,seconds=sec),indent=2))
    print('seconds',sec)
if __name__=='__main__':main()
