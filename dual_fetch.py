"""Fetch UCSD Amazon Review Data (2018), ratings-only files, byte-range resume."""
import os,subprocess,hashlib,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
base='https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFilesSmall/'
sizes={'CDs_and_Vinyl':189332114,'Books':2140933459}
step=4*1024**2
def retrieve(job):
    d,start=job
    p=Path('private/raw')/d/str(start)
    p.parent.mkdir(parents=True,exist_ok=True)
    end=min(start+step,sizes[d])-1
    for attempt in range(9):
        offset=p.stat().st_size if p.exists() else 0
        if offset+start==end+1:return
        if offset+start>end:raise ValueError(p)
        with p.open('ab') as f:
            subprocess.run(['curl.exe','-fsSL','--ssl-revoke-best-effort','--max-time','45','--range',f'{start+offset}-{end}',base+d+'.csv'],stdout=f)
    if p.stat().st_size!=end-start+1:raise ValueError(p)
if __name__=='__main__':
    start=time.monotonic()
    with ThreadPoolExecutor(10) as pool:
        for i,_ in enumerate(pool.map(retrieve,[(d,s) for d,n in sizes.items() for s in range(0,n,step)])):
            if i%10==0:print(i,round(time.monotonic()-start,1),flush=True)
