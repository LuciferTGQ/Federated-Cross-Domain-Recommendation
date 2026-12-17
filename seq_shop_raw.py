"""Extract real event timestamps from the cached original October archive."""
from pathlib import Path
import zipfile, numpy as np
out=Path('private/shop-raw')
out.mkdir(exist_ok=False)
codes={b'electronics':0,b'appliances':1,b'computers':2}
with zipfile.ZipFile('../FedHCDR-Retail/private/retail-oct.zip') as z,z.open('2019-Oct.csv') as f:
    files=[(out/(str(k)+'.bin')).open('wb') for k in range(3)]
    assert f.readline().startswith(b'event_time,event_type,product_id,category_id,category_code')
    pending=b''
    n=0
    while buf:=f.read(16*1024**2):
        rows,pending=(pending+buf).rsplit(b'\n',1)
        a=[[],[],[]]
        for row in rows.splitlines():
            t,typ,i,_,c,_,_,u,_=row.split(b',')
            k=codes.get(c.partition(b'.')[0])
            if k is None or typ not in (b'view',b'cart',b'purchase'):continue
            sec=((int(t[8:10])-1)*24+int(t[11:13]))*3600+int(t[14:16])*60+int(t[17:19])
            a[k].append((int(u),int(i),sec))
        for dest,block in zip(files,a):
            np.asarray(block,dtype=np.int32).tofile(dest)
            n+=len(block)
    assert not pending.strip()
    for dest in files:dest.close()
    print(n)
