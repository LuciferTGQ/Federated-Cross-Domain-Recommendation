"""Advance the frozen graph readout and source histories to the same start-of-year snapshot."""
from route_style import *
CUTOFF=16436
def rebuild(d):
    dest=cache/f'{d}_rolling.json'
    if dest.exists():return json.loads(dest.read_text())
    a=np.load(Path('../FedHCDR-Douban/private')/(d+'.npy'),mmap_mode='r')
    x=a[a[:,2]>=3]
    x[:,3]=x[:,3]//86400+1
    x=x[x[:,3]<CUTOFF]
    x=x[np.lexsort((x[:,3],x[:,1],x[:,0]))]
    x=x[np.r_[True,(np.diff(x[:,:2],axis=0)!=0).any(1)]]
    cnt=np.bincount(x[x[:,3]<end,1],minlength=x[:,1].max()+1)
    x=x[(cnt[x[:,1]]>=10)&(x[:,3]>=end)]
    tie=np.random.default_rng(4200+10*dom.index(d)+1).random(len(x))
    x=x[np.lexsort((tie,x[:,3],x[:,0]))]
    x=x[np.r_[True,(np.diff(x[:,[0,3]],axis=0)!=0).any(1)]]
    imap={int(i):k for k,i in enumerate(np.load(root/d/'items.npy'))}
    extra={}
    for u,i,_,t in x:
        if i in imap and u in idmap:extra.setdefault(idmap[u],[]).append([imap[i],int(t)])
    hist={u:(a+extra.get(u,[]))[-16:] for u,a in ev[d].items()}
    assert all([i for i,t in hist[idmap[r[0]]]]==r[1:-1] for r in read(d,'test'))
    dest.write_text(json.dumps(hist))
    print('updated',d,sum(len(extra.get(u,[])) for u in hist),flush=True)
    return hist
def advance():
    for d in dom:ev[d]={int(i):r for i,r in rebuild(d).items()}
if __name__=='__main__':
    advance()
