"""Study source-to-target transfer on validation only, conditional on local hardness."""
from relation_edges import *
from scipy.special import logsumexp,softmax
def local(d,big):
    if big:
        p=Path('private/expanded-encoder')/(d+'3')
        q=np.load(p/'queries.npz');z=q['c']
        x=np.load(root/'expanded'/(d+'3')/'valid_prior.npy',mmap_mode='r')[1]
        return q['ix'],z,x
    p=Path('private/temporal_graph/flow')/(d+'3')
    q=np.load(p/'panel.npz');z=q['c']
    w=np.array(json.loads(Path('temporal_graph/flow/rhythm.json').read_text())[d]['forward'],'f')
    x=np.zeros(z.shape,'f')
    for name,theta in [('readout',w[:5]),('time',w[5:])]:
        a=np.load(p/(name+'.npy'),mmap_mode='r')
        for i in range(0,len(z),256):
            sl=slice(i,i+256);y=z[sl]
            x[sl]+=np.einsum('ijk,k->ij',a[sl][np.arange(len(y))[:,None],y],theta)
    return q['ix'],z,x
def diagnostic(tag):
    big=tag=='expanded';ds=data(big)
    summary={}
    for d,(users,hist) in ds.items():
        p=root/tag/(d+'3')
        ix,c,base=local(d,big)
        for s in ds:
            if s==d:continue
            ids=np.load(p/(s+'ids.npz'));a,order=ids['a'],ids['p']
            inv=np.full(len(users),-1);inv[a]=np.arange(len(a))
            keep=inv[ix]>=0
            u=inv[ix[keep]].astype(int)
            y=c[keep];g=base[keep]
            prob=softmax(g,axis=1)
            rival=g.copy();rival[:,0]=-np.inf
            hard=np.argpartition(-rival,9,axis=1)[:,:10]
            k=sp.load_npz(p/(s+'.npz'))
            e=hist[3][a];e=sp.diags(1/np.diff(e.indptr).clip(min=1).astype('f'))@e
            pi=(e.sum(0).A1/len(a))[y]
            def stats(k):
                w=k[u];w=sp.diags(1/(.12+w.sum(1).A1))@w
                v=np.zeros(y.shape,'f')
                for i in range(0,len(y),256):
                    sl=slice(i,i+256)
                    v[sl]=np.take_along_axis((w[sl]@e).toarray(),y[sl],1)
                support=v>0
                prior=.001+pi
                lift=np.log((v+prior)/(w.sum(1).A1[:,None]*pi+prior))
                grad=lift[:,0]-(prob*lift).sum(1)
                return dict(n=len(u),positive=support[:,0].mean(),random=support[:,1:].mean(),
                            hard=np.take_along_axis(support,hard,axis=1).mean(),
                            slope=grad.mean(),se=grad.std()/len(u)**.5,
                            hard_margin=(lift[:,0]-np.take_along_axis(lift,hard,axis=1).mean(1)).mean())
            r=stats(k);wrong=stats(k[order][:,order].tocsr())
            key=s+'->'+d
            summary[key]={'aligned':r,'shuffled':wrong}
            print(tag,key,len(u),np.round([r['positive'],wrong['positive'],r['random'],r['hard'],r['slope'],wrong['slope'],r['se'],r['hard_margin'],wrong['hard_margin']],4),flush=True)
    Path('temporal_graph/relations',tag+'_sources.json').write_text(json.dumps(summary,default=float,indent=1))
if __name__=='__main__':
    for tag in sys.argv[1:]:diagnostic(tag)
