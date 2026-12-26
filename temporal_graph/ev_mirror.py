"""Control for capacity: fit the same 19-parameter choice module first with
only receiver data, then add transfer on top of the fixed recalibrated local.
"""
from ev_choice import *
from types import SimpleNamespace as NS
def mirror(p):
    prob=p.anchor.softmax(1)
    def center(x):return x-(x*prob).sum(1,keepdim=True)
    def scale(x):
        v=center(x)
        return torch.tanh(v/((prob*v.square()).sum(1,keepdim=True)+.05).sqrt())
    a,b,c=map(scale,[p.loc,p.ll,p.r])
    own=NS(channels=torch.stack([center(p.loc),center(p.ll),center(p.r)],-1),
        vars=torch.stack([1-2*p.rel,p.x[:,1],p.x[:,2],p.x[:,8],p.x[:,6],p.x[:,7],corr(p.loc,p.ll),
                          corr(p.loc,p.r),corr(p.ll,p.r),corr(p.r,p.anchor)],1),
        items=torch.stack([scale(p.anchor),c,a,b,(a*b+b*c+a*c)/3,(a+b+c)/3],-1))
    p.outside=p.cases;p.cases=[own]
    return p
def freeze(p,w):
    p.anchor=forecast(p,w,'element')
    p.cases=p.outside
    p.order=p.anchor.argsort(1,descending=True)
    p.inv=p.order.argsort(1)
    p.priority=(1+p.inv.to(p.anchor.dtype)).rsqrt()
    return p
def train_mirror(tag,s):
    f=home/'mirror_models'/tag/f'{s}.json'
    if f.exists():return json.loads(f.read_text())
    start=time.time();torch.cuda.reset_peak_memory_stats()
    tr=[mirror(load_choice(tag,s,d,j,True)) for d,j in frames(tag,rm.folds[tag][1])]
    z={'through':max(int(p.day.max()) for p in tr)}
    z['twin']=pair_train(tr,'element',[.01]*3+[0.]*16,True)
    for p in tr:freeze(p,gpu(np.asarray(z['twin']['coef'],float)))
    z['plus']=pair_train(tr,'element',[.1]*3+[0.]*16)
    z['flat_plus']=pair_train(tr,'constant',[.1]*3)
    z.update(seconds=time.time()-start,peakMB=torch.cuda.max_memory_allocated()/1e6)
    print('fit',tag,s,round(z['seconds'],2),np.round(z['twin']['coef'][:3],3),flush=True)
    f.parent.mkdir(exist_ok=True,parents=True);f.write_text(json.dumps(z,indent=1))
    return z
@torch.no_grad()
def eval_mirror(test,s,z):
    tag,js=tests[test];tag='a18' if tag=='return' else tag
    w={k:gpu(np.asarray(z[k]['coef'],'f')) for k in ['twin','plus','flat_plus']}
    for d,j in frames(tag,js):
        fn=path(test,s,d,j,'mirror')
        if fn.exists():continue
        p=freeze(mirror(load_choice(tag,s,d,j,False)),w['twin'])
        assert z['through']<p.cut
        res={'twin':rank(p,p.anchor),'plus':rank(p,forecast(p,w['plus'],'element')),
             'plus_swap':rank(p,forecast(p,w['plus'],'element',True)),
             'flat_plus':rank(p,forecast(p,w['flat_plus'],'constant'))}
        live=p.cases[0].status.cpu().numpy()
        rng=np.random.default_rng(s*14+j+3123)
        ix=[np.flatnonzero(live==a) for a in np.unique(live)]
        arr=[]
        for _ in range(32):
            perm=np.arange(len(live))
            for ii in ix:perm[ii]=rng.permutation(ii)
            arr.append(rank(p,forecast(p,w['plus'],'element',False,gpu(perm).long())))
        res['plus_shuffle']=np.stack(arr)
        fn.parent.mkdir(exist_ok=True,parents=True);np.savez_compressed(fn,**res)
    print('eval',test,s,flush=True)
if __name__=='__main__':
    for test in sys.argv[1:] or list(rm.folds):
        tag=tests[test][0]
        for s in seeds:eval_mirror(test,s,train_mirror('a18' if tag=='return' else tag,s))
