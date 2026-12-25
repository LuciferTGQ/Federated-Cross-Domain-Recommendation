"""Public catalog frozen, new events strictly before each forecast. Align only user-level summaries."""
from shift_drift import *
root=Path('private/stability')
def raw(tag,d):
    big=tag=='expanded'
    p=Path('private','amazon-expanded' if big else 'douban-seq',d)
    users=[int(r.split()[0]) for r in (p/'train_data.txt').read_bytes().splitlines()]
    if big:
        ids=(p.parent/'uids').read_bytes().splitlines()
        idx={ids[u]:i for i,u in enumerate(users)}
        items={a:i for i,a in enumerate((p/'catalog').read_bytes().splitlines())}
        rows=[];col=[];ts=[]
        with (p/'eligible.tsv').open('rb') as f:
            for line in f:
                u,seq=line.rstrip().split(b'\t')
                if u not in idx:continue
                for elt in seq.split():
                    key,t=elt.rsplit(b':',1)
                    if key in items:
                        rows.append(idx[u]);col.append(items[key]);ts.append(int(t))
        return len(users),len(items),*[np.asarray(v,'i') for v in (rows,col,ts)]
    raw=np.load(Path('../FedHCDR-Douban/private')/(d+'.npy'),mmap_mode='r')
    items=np.load(p/'items.npy');a=raw[raw[:,2]>=3]
    row=np.full(max(max(users),a[:,0].max())+1,-1,'i');row[users]=np.arange(len(users))
    col=np.full(max(max(items),a[:,1].max())+1,-1,'i');col[items]=np.arange(len(items))
    u=row[a[:,0]];i=col[a[:,1]];t=(a[:,3]//86400+1).astype('i')
    ok=(u>=0)&(i>=0)
    u,i,t=u[ok],i[ok],t[ok]
    ix=np.lexsort((t,i,u));u,i,t=u[ix],i[ix],t[ix]
    m=np.r_[True,(np.diff(i)!=0)|(np.diff(u)!=0)]
    return len(users),len(items),u[m],i[m],t[m]
def standard(z):
    return ((z-z.mean(0))/z.std(0).clip(min=.05)).clip(-3,3).astype('f')
def profile(U,N,r,i,t,now):
    age=now-t
    def mass(w):return np.bincount(i,weights=w,minlength=N)
    cnt=mass(None);year=mass(np.exp2(-age/365));quarter=mass(np.exp2(-age/90))
    first=np.zeros(N);np.maximum.at(first,i,age)
    last=np.full(N,10000);np.minimum.at(last,i,age)
    gap=np.full(U,10000);np.minimum.at(gap,r,age)
    # Absolute and relative demand, catalog lifetime, recency.
    a=np.log1p(cnt);y=np.log1p(year);q=np.log1p(quarter)
    item=standard(np.stack([a,y-a,q-y,np.log1p(first),np.log1p(last),np.log1p(year*4)-a],1))
    # User taste is based on leave-one-out mass and age of each item at the time of adoption.
    adoption=standard(np.stack([np.log(cnt[i]),np.log1p(first[i]-age),
                  np.log1p(np.maximum(year[i]-np.exp2(-age/365),0))-np.log(cnt[i])],1))
    def per(w):return np.bincount(r,weights=w,minlength=U)
    count=per(None)
    def avg(w):return np.stack([per(w*v) for v in adoption.T],1)/per(w).clip(min=.0001)[:,None]
    regular=avg(np.ones(len(i)))
    recent=avg(np.exp2(-(age-gap[r])/90))
    conf=per(np.exp2(-age/365))
    style=standard(np.column_stack([np.log1p(count),np.log1p(gap),np.log1p(conf),regular,recent-regular]))
    style[count==0]=0
    return dict(style=style,item=item,confidence=conf.astype('f'),size=count,gap=gap)
def build(tag):
    p=root/tag/'profiles';p.mkdir(exist_ok=True,parents=True)
    for d in domains(tag):
        if all((p/f'{d}{j}.npz').exists() for j in [3,4,5]):continue
        U,N,r,i,t=raw(tag,d)
        for j in [3,4,5]:
            now=cut(tag,j);ok=t<now
            z=profile(U,N,r[ok],i[ok],t[ok],now)
            gid=np.load(source/tag/(d+'5')/'hist.npz')['uid']
            assert len(gid)==U
            np.savez(p/f'{d}{j}.npz',**z,gid=gid)
            print(tag,d,j,ok.sum(),U,N,flush=True)
if __name__=='__main__':
    for key in sys.argv[1:]:build(key)
