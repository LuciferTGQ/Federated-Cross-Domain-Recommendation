from core import *
def variants(scene,d,split,seed):
    pop,cos,net,e,r,delta=batch(scene,d,split,seed)
    y=root/scene/split/d
    pen,shared,wrong=[get(y,n) for n in ('pen','shared',f'wrong-{seed}')]
    dot=delta+pen
    yield 'cal',r
    yield 'profile',r+delta
    yield 'penalty',r-pen
    yield 'dot',r+dot
    yield 'overlap',r+shared
    yield 'nonoverlap',r+(dot-shared)
    yield 'wrong',r+wrong
    yield 'half',r+.5*delta
    yield 'cos',cos
    yield 'cos_half',cos+.5*delta
    yield 'cos_equal',cos+e.mean(-1)
    yield 'cos_profile',cos+delta

def run(scene,split,fn=variants):
    a={}
    for seed in seeds:
        for d in scenes[scene]:
            for name,v in fn(scene,d,split,seed):
                a.setdefault(name,[]).append(metric(v))
    a={k:np.asarray(vals).reshape(len(seeds),len(scenes[scene]),-1,3) for k,vals in a.items()}
    for k,v in a.items():
        print(scene,split,k,v.mean((0,1,2)).round(3),v.mean((0,2))[:,0].round(3),flush=True)
    return a
if __name__=='__main__':
    dump('probe.json',{s:{k:info(v) for k,v in run(s,'valid').items()} for s in scenes})
