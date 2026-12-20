"""Training-only check of whether target consumers are unusually similar in the source."""
from core import *
from components import rotate
def analyze(scene):
    ds=scenes[scene]
    xs={d:train_matrix(data(scene,d)) for d in ds}
    sim={}
    for s,x in xs.items():
        z=whiten(source_view(x))
        z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-8)
        sim[s]=z@z.T
    result={}
    for d,x in xs.items():
        # Unique undirected co-consumers, pair counts do not grow with number of shared items.
        f=x.sum(0).A1
        stats={}
        for k,mask in [('all',f>=2),('2-5',(f>=2)&(f<=5)),('6-20',(f>=6)&(f<=20)),('21+',f>20)]:
            a=x[:,mask]
            i,j=np.nonzero(np.triu((a@a.T).toarray(),1))
            pairs={}
            for s in srcs(scene,d):
                g=sim[s]
                vals=g[i,j]
                null=[]
                for seed in range(32):
                    p=rotate(xs[s],987+seed)
                    null.append(g[p[i],p[j]].mean())
                pairs[s]=rnd([vals.mean(),np.mean(null),vals.mean()-np.mean(null),np.median(vals)])
            stats[k]=dict(n=len(i),by_source=pairs,mean_excess=float(np.mean([v[2] for v in pairs.values()])))
        result[d]=stats
        print(scene,d,[round(v['mean_excess'],4) for v in stats.values()],[v['n'] for v in stats.values()],flush=True)
    return result
if __name__=='__main__':
    dump('structure.json',{s:analyze(s) for s in scenes})
