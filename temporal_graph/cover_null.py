"""Do the shared temporal statistics and validation calibration suffice without a neural encoder?"""
from shift_residual import *
from collections import defaultdict
out=Path('private/coverage/TimeOnly')
def prior(tag,d,j):
    if j==5:return np.load(source/tag/(d+'5')/'time.npy',mmap_mode='r')
    from relation_top import full_prior
    class Slice:
        def __getitem__(self,sl):
            return full_prior(SimpleNamespace(tag=tag,domain=d),'valid' if j==3 else 'test',sl).cpu().numpy()
    return Slice()
class Masked:
    def __init__(self,prefix,dense,n):
        self.x=gpu(prefix).long()
        self.z=dense;self.n=n
    def __getitem__(self,sl):
        v=np.array(self.z[sl]);x=self.x[sl]
        r,c=torch.where(x<self.n)
        v[r.cpu().numpy(),x[r,c].cpu().numpy()]=-np.inf
        return v
def run(tag):
    (out/tag).mkdir(exist_ok=True,parents=True)
    for d in domains(tag):
        dest=out/tag/(d+'_replay.npz')
        if dest.exists():continue
        rec={}
        for j in (3,4,5):
            p=panel(tag,d,j,42);z=prior(tag,d,j)
            x=np.load(source/tag/(d+str(j))/'q.npz')['x']
            p.base=Masked(x,z,len(p.item))
            if j==3:
                make_fit(p)
                local,info=train(p,'local')
                w=learn(p,'joint',delta(p,'local',local))
                cfg=dict(local=info,gate=w.cpu().tolist())
                continue
            rows=defaultdict(list)
            a=model(p,'local',local)[0];g=gate(p,'joint',w)
            for sl in batches(p.n):
                y=gpu(p.base[sl])
                b=y+a[sl]@p.item.T
                l,u=signals(p,sl)
                t=b+g[sl,:1]*l+g[sl,1:]*u
                for k,v in [('rolling',y),('local',b),('joint',t)]:
                    rows[k].append(ranks(v,p,sl))
            for k,v in rows.items():rec[f'{j}/{k}']=torch.cat(v,1).cpu().numpy()
            rec[f'{j}/id']=p.uid
            print(tag,d,j,[round(metrics(rec[f'{j}/{k}'][1]).mean(0)[0],5) for k in rows],flush=True)
        np.savez(dest,**rec)
        dest.with_suffix('.json').write_text(json.dumps(cfg,indent=1))
if __name__=='__main__':
    for tag in sys.argv[1:]:run(tag)
