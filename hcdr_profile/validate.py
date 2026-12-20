from probe import *
learn=json.loads((out/'learned.json').read_text())
def parts(scene,d,split,seed):
    pop,cos,net,e,r,delta=batch(scene,d,split,seed)
    q=learn[scene][d]
    h=cal[scene][str(seed)]['c']*net
    for key in ['cond','joint','global_joint','fixed','equal']:
        a,b,*w=q[key]
        base=a*pop+b*cos+h
        if key=='cond':
            yield 'base',base
            yield 'base_full',base+delta
        yield key,base+(e@np.asarray(w,np.float32) if len(w)>1 else e.mean(-1)*w[0])
if __name__=='__main__':
    dump('validation.json',{s:{k:info(v) for k,v in run(s,'valid',parts).items()} for s in scenes})
