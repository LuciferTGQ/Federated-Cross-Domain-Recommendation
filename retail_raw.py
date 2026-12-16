"""October 2019 anonymous marketplace events. Retain one edge per user and item."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import zipfile
import numpy as np
from retail_download import archive, folder

DOM = ('Electronics','Appliances','Computers')
if __name__=='__main__':
    codes = {name.lower().encode(): j for j,name in enumerate(DOM)}
    counts = Counter()
    with zipfile.ZipFile(archive) as z, z.open('2019-Oct.csv') as src, (folder/'events.bin').open('wb') as out:
        header=src.readline().strip().split(b',')
        assert [header[i] for i in (1,2,4,7)] == [b'event_type',b'product_id',b'category_code',b'user_id']
        pending=b''
        while block := src.read(16*1024**2):
            lines,pending=(pending+block).rsplit(b'\n',1)
            buf=[]
            for row in lines.splitlines():
                fields=row.split(b',')
                assert len(fields)==9
                counts[fields[1].decode()]+=1
                k=codes.get(fields[4].partition(b'.')[0])
                if k is not None and fields[1] in (b'view',b'cart',b'purchase'):
                    buf.append((int(fields[7]),int(fields[2]),k))
            np.asarray(buf,dtype=np.int64).tofile(out)
        assert not pending.strip()
    print(counts,flush=True)
    a=np.memmap(folder/'events.bin',dtype=np.int64,mode='r').reshape(-1,3)
    data={}
    shared=None
    owner=set()
    for j,d in enumerate(DOM):
        x=a[a[:,2]==j,:2]
        # Numeric user/item IDs in this release fit in 32 bits.
        assert x.max()<2**32
        encoded=(x[:,0]<<32)+x[:,1]
        keys=np.unique(encoded)
        users=keys>>32
        items=keys & 0xffffffff
        assert not owner.intersection(np.unique(items))
        owner.update(np.unique(items))
        ids,freq=np.unique(users,return_counts=True)
        valid=ids[freq>=5]
        shared=valid if shared is None else np.intersect1d(shared,valid)
        data[d]=dict(events=len(x),edges=len(users),users=len(ids),items=len(np.unique(items)))
        print(d,data[d],flush=True)
        np.save(folder/(d+'.npy'),np.column_stack((users,items)))
    print('shared >=5 per domain',len(shared))
    np.save(folder/'shared.npy',shared)
    with archive.open('rb') as f:
        sha=hashlib.file_digest(f,'sha256').hexdigest()
    Path('retail_source.json').write_text(json.dumps(dict(sha256=sha,events=counts,domains=data,shared5=len(shared)),indent=2))
