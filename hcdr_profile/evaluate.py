from validate import *
def candidates(scene,d,split,seed):
    pop,cos,net,e,r,delta=batch(scene,d,split,seed)
    q=learn[scene][d]
    a,b,*w=q['cond']
    base=a*pop+b*cos
    h=cal[scene][str(seed)]['c']*net
    val=base+h
    ext=e@np.asarray(w,np.float32)
    y=root/scene/split/d
    pen=get(y,'new-pen')
    yield 'D',cos+net
    yield 'cos',cos
    yield 'cal',r
    yield 'profile',r+delta
    yield 'half',r+.5*delta
    yield 'base',val
    yield 'base_full',val+delta
    yield 'cal_new',r+ext
    yield 'cond',val+ext
    yield 'equal',val+e.mean(-1)*q['equal'][2]
    yield 'simple',val+e.mean(-1)
    yield 'wrong',val+get(y,'new-wrong-'+str(seed))
    yield 'penalty',val-pen
    yield 'dot',val+(ext+pen)
    yield 'no_net',base+ext
    yield 'no_net_base',base
    yield 'global_joint',q['global_joint'][0]*pop+q['global_joint'][1]*cos+h+e@np.asarray(q['global_joint'][2:],np.float32)
    yield 'fixed',r+e@np.asarray(q['fixed'][2:],np.float32)
def pair(x,m):
    avg=x.mean((0,1))
    boot=(m@avg)/len(avg)
    return dict(gap=rnd(avg.mean(0)),interval=rnd(np.quantile(boot,[.025,.975],axis=0)),seeds=rnd(x.mean((1,2))),domains=rnd(x.mean((0,2))))
def profiles(s,split,x,y):
    # All quantities use expected tie handling; no tie-based 0/1 labels for rank 1.
    masks=np.stack([get(panel(s,d,split),'cos')[:,0]>np.log(.03)+1e-5 for d in scenes[s]])
    diff=(y-x).mean(0)
    stats={}
    for k,h in [('path',masks),('no_path',~masks)]:
        stats[k]=dict(n=int(h.sum()),fraction=float(h.mean()),gap=rnd(diff[h].mean(0)),part=rnd((diff*h[:,:,None]).mean((0,1))))
    return stats
def top(s,split):
    vals=[]
    for seed in seeds:
        for d in scenes[s]:
            row=[]
            for k,v in candidates(s,d,split,seed):
                if k not in ['cal','profile','base','cond']: continue
                lo=(v>v[:,:1]).sum(1)
                eq=(v==v[:,:1]).sum(1)
                row.append(np.stack([(lo==0)/eq, (np.minimum(eq,np.maximum(3-lo,0))/eq)],1))
            vals.append(row)
    return dict(zip(['cal','profile','base','cond'],rnd(np.mean(vals,(0,2))*100)))
def assess(s,split):
    a=run(s,split,candidates)
    n=a['base'].shape[2]
    m=np.random.default_rng(2317).multinomial(n,np.full(n,1/n),size=3000).astype(float)
    result={k:info(v) for k,v in a.items()}
    gaps={k:pair(a['cond']-v,m) for k,v in a.items() if k!='cond'}
    outdir=root/s/split
    np.savez_compressed(outdir/'paired.npz',**a)
    return dict(scores=result,cond_minus=gaps,by_path=profiles(s,split,a['base'],a['cond']),top1_top3=top(s,split),
                previous_by_path=profiles(s,split,a['cal'],a['profile']),base_minus_cal=pair(a['base']-a['cal'],m))
if __name__=='__main__':
    for split in ['test','clean']:
        dump(split+'.json',{s:assess(s,split) for s in scenes if s=='FKCB' or split!='clean'})
