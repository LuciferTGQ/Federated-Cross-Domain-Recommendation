"""Verify category boundaries in the October source. Retain only aggregate evidence."""
from pathlib import Path
from collections import Counter
from itertools import combinations
import json,zipfile,numpy as np
keys=['Electronics','Appliances','Computers']
cats={k.lower().encode():Counter() for k in keys}
with zipfile.ZipFile('../FedHCDR-Retail/private/retail-oct.zip') as z,z.open('2019-Oct.csv') as f:
    next(f)
    pending=b''
    while buf:=f.read(16*1024**2):
        rows,pending=(pending+buf).rsplit(b'\n',1)
        for row in rows.splitlines():
            code=row.split(b',',5)[4]
            prefix=code.partition(b'.')[0]
            if prefix in cats:cats[prefix][code]+=1
    assert not pending.strip()
products={}
out=dict(categories={},pairs={})
for j,d in enumerate(keys):
    events=np.fromfile(f'private/shop-raw/{j}.bin',dtype=np.int32).reshape(-1,3)
    counts=cats[d.lower().encode()]
    assert counts.total()==len(events)
    products[d]=np.unique(events[:,1])
    out['categories'][d]=dict(items=len(products[d]),events=len(events),top={s.decode():i for s,i in counts.most_common(6)})
for a,b in combinations(keys,2):
    out['pairs'][a+'-'+b]=int(len(np.intersect1d(products[a],products[b])))
Path('shop/categories.json').write_text(json.dumps(out,indent=2))
print(out)
