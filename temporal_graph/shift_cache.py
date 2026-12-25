"""Cache exact full scores, including masked prefix, for same-model comparisons."""
from pt_anchor import *
root=Path('private/stability')
@torch.no_grad()
def run(tag,seed):
    start=time.time()
    home=root/tag/str(seed);home.mkdir(exist_ok=True,parents=True)
    big=tag=='expanded';bs,_=ready(big)
    _,ms,_=load(bs,big,'recent_silent',seed)
    co=json.loads((pub/f'{tag}_recent_silent_{seed}_rolling.json').read_text())['coeff']
    for b,m in zip(bs,ms):
        d=b.domain;m.requires_grad_(False);m.eval()
        center=train_center(m,b)
        for j,part in [(3,'valid'),(4,'test'),(5,'later')]:
            file=home/f'{d}{j}.npy'
            if file.exists():continue
            q=inputs(b,j) if j!=5 else current_data(b)
            a=np.lib.format.open_memmap(file.with_suffix('.tmp'),mode='w+',shape=(len(q.x),b.n),dtype='f')
            ref=[]
            for sl,z in predict_batches(m,b,part):
                s=(later_prior if j==5 else full_prior)(b,part,sl)+co[d]['local']*(z-center)
                x=q.x[sl];rows,col=torch.where(x<b.n)
                s[rows,x[rows,col]]=-torch.inf
                a[sl]=s.cpu().numpy()
                if j!=3:ref.append(ranks(s,x,q.c[sl]))
            del a
            if ref:
                with np.load(store/tag/str(seed)/f'anch{j}.npz') as old:
                    new=np.concatenate(ref,1);prev=old[d+'/base']
                    ix=new!=prev
                    if ix.any():
                        print('rank audit',tag,d,j,seed,int(ix.sum()),int(np.min(prev[ix])),int(np.max(abs(new-prev))),flush=True)
                        assert np.min(prev[ix])>20 and np.max(abs(new-prev))<=2
            file.with_suffix('.tmp').replace(file)
        print(tag,d,seed,round(time.time()-start,1),flush=True)
if __name__=='__main__':
    for arg in sys.argv[1:]:
        tag,s=arg.split(':');run(tag,int(s));gc.collect()
