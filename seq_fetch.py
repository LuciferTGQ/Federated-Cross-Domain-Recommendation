"""Retrieve original FedDCSR sequence files from the authors' public Drive."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,re,subprocess,json,sys
root='1NnZN3LhzdpxwaHiOW8GAUS8noTbdLlQt'
dest=Path('private/seq')
def get(url):
    return subprocess.check_output(['curl.exe','-fsSL','--ssl-revoke-best-effort','--max-time','55','--retry','1',url])
def entries(folder):
    page=get('https://drive.google.com/drive/folders/'+folder).decode()
    return [(title.split()[0],key) for key,title in re.findall(r'data-id="([\w-]{20,})" data-selection-key=.*?data-tooltip="([^"]+)',page)]
def fetch(job):
    d,n,key=job
    p=dest/d/n
    p.parent.mkdir(exist_ok=True,parents=True)
    if not p.exists():
        for url in ['https://drive.usercontent.google.com/download?id='+key+'&export=download&confirm=t','https://drive.google.com/uc?export=download&id='+key]:
            try:
                b=get(url)
                if b and re.fullmatch(rb'[0-9\s]+',b):
                    p.write_bytes(b)
                    break
            except Exception as e:print(e,flush=True)
    b=p.read_bytes()
    print(d,n,len(b),flush=True)
    return [d,n,key,len(b),hashlib.sha256(b).hexdigest(),len(b.splitlines())]
if __name__=='__main__':
    names=sys.argv[1:] or ['Food','Kitchen','Clothing','Beauty']
    with ThreadPoolExecutor(8) as pool:
        domains=dict(entries(root))
        jobs=[]
        for d,rows in zip(names,pool.map(entries,[domains[d] for d in names])):
            print(d,rows,flush=True)
            jobs += [(d,n,k) for n,k in rows if n in ('train_data.txt','valid_data.txt','test_data.txt','num_items.txt','item_users.txt')]
        records=list(pool.map(fetch,jobs))
    out=Path('comparison')/('seq-'+''.join(n[0] for n in names)+'.json')
    out.write_text(json.dumps(records,indent=2))
