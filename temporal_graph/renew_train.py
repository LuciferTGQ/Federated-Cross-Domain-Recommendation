"""Retrain the local temporal HCDR from scratch at each origin. No test-directed stopping."""
from relation_backbone import *
from cover_mbg_data import lookup
from sparse_summary import metrics
root=Path('private/renew')
epochs=8 # prior frozen seed-42 validation optimum. Fixed for every domain and origin.
def matrix(z,limit,n):
    users=len(z['uid'])
    r=np.repeat(np.arange(users),np.diff(z['offset']))
    ok=z['day']<limit
    h=sp.csr_matrix((np.ones(ok.sum(),'f'),(r[ok],z['item'][ok])),shape=(users,n))
    return h
def build(z,d,path):
    n=int(z['n']);X=z['x'];x=gpu(X[:,:-1]).long()
    y=gpu(np.where(X[:,1:]==n,-1,X[:,1:])).long()
    dates=z['t'][:,1:]
    cuts=[0,14610,16071,int(z['cut'])]
    b=SimpleNamespace(n=n,gids=gpu(z['uid']),domain=d,frames=[None],lookup=[None],groups=[])
    for j,(a,c) in enumerate(zip(cuts,cuts[1:])):
        if j:
            h=matrix(z,a,n)
            b.frames.append(frame(h,j))
            # All past events enter the encoder. A bounded, daily context is used for co-occurrence.
            tmp=path/f'votes{j}.npz'
            if not tmp.exists():
                r,k=np.where((z['t']<a)&(X<n))
                h=sp.csr_matrix((np.ones(len(r),'f'),(r,X[r,k])),shape=(len(X),n))
                ids,w=lookup(h)
                np.savez(tmp,ids=ids,w=w)
            with np.load(tmp) as u:b.lookup.append((gpu(u['ids']),gpu(u['w'])))
        labels=y.masked_fill(gpu((dates<a)|(dates>=c)),-1)
        b.groups.append((torch.where((labels>=0).any(1))[0],labels))
    assert sum(int((v>=0).sum()) for _,v in b.groups)==int((y>=0).sum())
    b.x=x
    return b
def infer(z,d,path,m,b,*,dense=False,replay=False,check=False):
    m.eval()
    with torch.no_grad():
        h=matrix(z,int(z['cut']),b.n)
        b.frames.append(frame(h,3))
        X=z['x'];r,k=np.where(X<b.n)
        daily=sp.csr_matrix((np.ones(len(r),'f'),(r,X[r,k])),shape=h.shape)
        a,w=lookup(daily)
        b.lookup.append((gpu(a),gpu(w)))
        feat=m.encode(b.frames[3])
        def logit(ix):
            x=gpu(X[ix]).long();usr=gpu(ix).long()
            hid=m.predict(x,usr,feat)
            return m.logits(hid,x,torch.arange(len(ix),device='cuda'),(x<b.n).sum(1)-1,3)
        # Calibrate item bias on a fixed uniform subsample of prefix accounts.
        ix=np.random.default_rng(17).permutation(len(X))[:2048]
        center=sum(logit(a).sum(0) for a in np.array_split(ix,16))/len(ix)
        q=np.flatnonzero(z['y']>=0)
        if replay:
            with np.load(path/'query.npz') as old:
                assert np.array_equal(q,old['q'])
                print('center drift',np.percentile(np.abs(center.cpu().numpy()-old['center']),[50,99,100]))
                assert np.allclose(center.cpu().numpy(),old['center'],atol=5e-5,rtol=2e-5)
        else:
            np.savez(path/'query.npz',q=q,center=center.cpu().numpy())
        dest=path/'logits.npy'
        if dense and dest.exists():raise FileExistsError(dest)
        if dense:
            tmp=path/'export.part.npy'
            if tmp.exists():raise FileExistsError(tmp)
            logits=np.lib.format.open_memmap(tmp,mode='w+',shape=(len(q),b.n),dtype='f')
        if check:previous=np.load(dest,mmap_mode='r')
        rr=[];items=torch.arange(b.n,device='cuda')
        for i in range(0,len(q),128):
            sl=slice(i,i+128);u=z['row'][q[sl]]
            t=logit(u);seen=h[u].tocoo()
            t[gpu(seen.row).long(),gpu(seen.col).long()]=-torch.inf
            ref=gpu(z['y'][q[sl]]).long()
            v=t.gather(1,ref[:,None]);assert torch.isfinite(v).all()
            rank=1+((t>v)|((t==v)&(items<ref[:,None]))).sum(1)
            rr.append(rank.cpu().numpy())
            if dense:logits[sl]=t.cpu().numpy()
            if check:
                copy=t.cpu().numpy()
                assert np.array_equal(np.isfinite(copy),np.isfinite(previous[sl]))
                finite=np.isfinite(copy)
                err=np.abs(copy[finite]-previous[sl][finite])
                if i==0:print('first block |error|',np.percentile(err,[50,99,100]))
                assert err.max()<5e-5
        ranks=np.concatenate(rr)
        if replay:
            original=np.load(path/'raw.npy')
            changed=(original!=ranks)
            print('replayed',len(q),'rank drift',int(changed.sum()),'top10 flips',int(((original<=10)!=(ranks<=10)).sum()))
            if np.any(changed & ((original<=10)|(ranks<=10))):raise ValueError('Historical top-10 drift')
            if dense:np.save(path/'raw_replayed.npy',ranks)
        else:np.save(path/'raw.npy',ranks)
        if dense:
            del logits
            tmp.rename(dest)
        return metrics(ranks).mean(0)
def fit(year,d,seed):
    home=root/'train'/str(seed)/str(year)/d
    home.mkdir(exist_ok=True,parents=True)
    if (home/'done.json').exists():return
    src=root/'frames'/str(year)/d/'data.npz'
    if not src.exists():raise FileNotFoundError(src)
    z=dict(np.load(src));t=time.time()
    torch.manual_seed(seed);torch.cuda.reset_peak_memory_stats()
    b=build(z,d,home);m=make(b,'recent',True)
    opt=torch.optim.Adam(m.parameters(),lr=.003,foreach=False)
    gen=torch.Generator(device='cuda').manual_seed(seed+890)
    print(year,d,len(b.x),b.n,[len(ix) for ix,_ in b.groups],int(time.time()-t),flush=True)
    losses=[];prior=0
    if (home/'last.pt').exists():
        st=torch.load(home/'last.pt',map_location='cpu',weights_only=True)
        m.load_state_dict(st['model']);opt.load_state_dict(st['opt'])
        torch.set_rng_state(st['cpu']);torch.cuda.set_rng_state(st['cuda']);gen.set_state(st['gen'])
        losses=st['losses'];prior=st['seconds'];del st
    for rnd in range(len(losses)+1,epochs+1):
        m.train();batches=[];meter=[]
        for j,(ix,_) in enumerate(b.groups):
            for u in ix[torch.randperm(len(ix),device='cuda')].split(1280):batches.append((j,u))
        for idx in torch.randperm(len(batches)).tolist():
            round_cooling.cool()
            j,u=batches[idx];y=b.groups[j][1][u];row,pos=torch.where(y>=0)
            opt.zero_grad(set_to_none=True)
            f=m.encode(b.frames[j]);x=b.x[u]
            hid=m.predict(x,u,f);loss=loss_large(m,b,x,row,pos,j,hid,y[row,pos],gen)
            if j:loss=loss+m.aux(u,None,b.frames[j],f)
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
            meter.append(loss.detach());del hid,f,loss
        value=float(torch.stack(meter).mean());losses.append(value)
        if not np.isfinite(value):raise FloatingPointError(value)
        if rnd%4==0:
            torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),
               gen=gen.get_state(),losses=losses,seconds=prior+time.time()-t),home/'temp.pt')
            (home/'temp.pt').replace(home/'last.pt')
        print(year,d,rnd,round(value,4),int(prior+time.time()-t),int(torch.cuda.max_memory_allocated()/1e6),flush=True)
    del opt
    result=infer(z,d,home,m,b,dense=os.environ.get('FEDCDR_STORE_DENSE')=='1')
    info=dict(year=year,d=d,seed=seed,losses=losses,epochs=epochs,covered=result.tolist(),
          seconds=prior+time.time()-t,peakMB=torch.cuda.max_memory_allocated()/1e6)
    (home/'done.json').write_text(json.dumps(info,indent=1))
    print(year,d,'done',np.round(result,4),int(info['seconds']),flush=True)
if __name__=='__main__':
    for year in sys.argv[1:]:
        for d in ['CDs_and_Vinyl','Movies_and_TV','Books']:
            fit(int(year),d,42);gc.collect();torch.cuda.empty_cache()
