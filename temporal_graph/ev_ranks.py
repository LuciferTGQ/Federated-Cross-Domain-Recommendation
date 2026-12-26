"""Decompose reciprocal rank change exactly into top-1, 2..10 and tail boundaries."""
from pathlib import Path
import csv
from collections import defaultdict
import numpy as np
base=Path("private/evidence")
def add(a,b):
    one=.5*((a==1).astype('f')-(b==1).astype('f'))
    tail=1/np.maximum(a,11)-1/np.maximum(b,11)
    top=1/a-1/b-one-tail
    return np.stack([one,top,tail,(a==1)&(b>1),(b==1)&(a>1),(a<=10)&(b>10),(b<=10)&(a>10)],1)
def decompose(source,scopes,left,right):
    rows=[]
    for name,keys in scopes.items():
        d=defaultdict(list)
        for key in keys:
            for s in [42,2026,2027]:
                for fn in sorted((base/source/key/str(s)).glob('*.npz')):
                    dom=fn.stem.rstrip('0123456789')
                    with np.load(fn) as f:
                        arr=add(f[left],f[right])
                        d[dom].append(arr);d['all'].append(arr)
        for dom,parts in d.items():
            a=np.vstack(parts)
            rows.append([name,dom,left,right,len(a)//3,*np.round(100*a[:,:3].mean(0),8),*a[:,3:].sum(0).astype(int)])
    return rows
if __name__=='__main__':
    scopes={'amazon':['a17','a18','return'],'douban':['d16','d17'],'ar17':['ar17'],'dr':['dr16','dr17']}
    scopes.update({a:[a] for a in ['a17','a18','return','d16','d17','dr16','dr17']})
    rows=decompose('mirror',scopes,'plus','twin')+decompose('mirror',scopes,'plus','plus_swap')
    if (base/'online'/'short_results.csv').exists():
        rows+=decompose('online',{'short_amazon':['fast17','fast18'],'short_douban':['fastd16','fastd17']},'online','blend')
    with (base/'rank_components.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('scope domain arm reference n top1_pp below1_to10_pp tail_pp enter1_x3 exit1_x3 enter10_x3 exit10_x3'.split());w.writerows(rows)
    for row in rows:
        if row[1]=='all' and row[3]!='plus_swap':print(*row)
