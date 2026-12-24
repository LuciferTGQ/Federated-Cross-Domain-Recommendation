"""Content vs dispersion. Same off-diagonal account pairs for every encoder, no labels."""
from relation_eval import *
def cosine(h,u,v):
    x=h[u];y=h[v]
    return x.multiply(y).sum(1).A1/np.sqrt(np.diff(x.indptr)*np.diff(y.indptr))
def build(bs):
    result={}
    for b in bs:
        for s in bs:
            if s is b:continue
            path=out/b.tag/(b.domain+'3')
            npz=np.load(path/(s.domain+'ids.npz'))
            a,u,p=npz['a'],npz['b'],npz['p']
            gen=np.random.default_rng(17+len(a))
            l=gen.integers(0,len(a),size=200000)
            r=(l+gen.integers(1,len(a),size=len(l)))%len(a)
            target=cosine(b.h[3],a[l],a[r])
            origin=cosine(s.h[3],u[l],u[r])
            result[s.domain+'->'+b.domain]=[s.domain,gpu(u),gpu(p),gpu(l),gpu(r),target,origin]
    return result
@torch.no_grad()
def measure(bs,big,ops,mode,seed):
    _,ms,_=load(bs,big,mode,seed);active={}
    for b,m in zip(bs,ms):
        m.encode(b.frames[3])
        active[b.domain]=m.enc.lo_model.U_s
    outm={}
    for key,(src,u,p,l,r,t,o) in ops.items():
        v=active[src][u];z=F.normalize(v-v.mean(0),dim=1)
        def sim(ix):
            a=z[ix]
            return torch.cat([(a[x]*a[y]).sum(1) for x,y in zip(l.split(8192),r.split(8192))]).cpu().numpy()
        real=sim(torch.arange(len(z),device=z.device));wrong=sim(p)
        c=np.corrcoef([o,t,real,wrong])
        outm[key]=dict(source_fit=c[0,2],target_fit=c[1,2],target_wrong=c[1,3],direct=c[0,1])
    return outm
if __name__=='__main__':
    tag=sys.argv[1];big=tag=='expanded'
    bs,_=ready(big);ops=build(bs)
    dest=pub/(tag+'_geometry.json')
    info=json.loads(dest.read_text()) if dest.exists() else {}
    previous_mtime=dest.stat().st_mtime if dest.exists() else 0
    for mode in sys.argv[3:]:
        for seed in map(int,sys.argv[2].split(',')):
            if mode+'_'+str(seed) in info and previous_mtime >= (out/tag/f'{mode}_{seed}'/'ranks.npz').stat().st_mtime:continue
            v=measure(bs,big,ops,mode,seed)
            info[mode+'_'+str(seed)]=v
            print(mode,seed,np.round(np.mean([list(r.values()) for r in v.values()],0),4),flush=True)
            dest.write_text(json.dumps(info,indent=1))
