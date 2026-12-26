"""Conditional pair likelihood on the original local slate, with symmetric
rank weights. The rank weighting function is determined from the local ordering before labels.
"""
from ev_order import *
from scipy.optimize import minimize
def load_choice(tag,s,d,j,train):
    p=load(tag,s,d,j,train)
    cfg=json.loads((home/'order_models'/tag/f'{s}.json').read_text())
    p.anchor=policy(p,'local2',cfg['local2']['coef'])
    p.order=p.anchor.argsort(1,descending=True)
    p.inv=p.order.argsort(1)
    p.priority=(1+p.inv.to(p.anchor.dtype)).rsqrt()
    prob=p.anchor.softmax(1)
    def center(x):
        return x-(prob*x).sum(1,keepdim=True)
    def scale(x):
        v=center(x)
        return torch.tanh(v/((prob*v.square()).sum(1,keepdim=True)+.05).sqrt())
    for b in p.cases:
        # Subscriber/user, then candidate-specific information. Agreement is
        # evaluated on the same proposed item, not only on the entire slate.
        b.vars=b.input[:,[1,2,3,4,6,7,8,9,10,11]]
        b.channels=torch.stack([center(x) for x in [b.raw,b.lk,b.kl]],-1)
        a,l,k=[scale(x) for x in [b.raw,b.lk,b.kl]]
        align=(a*l+a*k+l*k)/3
        b.items=torch.stack([scale(p.anchor),scale(p.r),scale(p.loc),
                              scale(p.ll),align,(a+l+k)/3],-1)
    return p
def forecast(p,w,kind,wrong=False,perm=None):
    b=p.cases[int(wrong)]
    shift=b.channels@w[:3]
    if kind=='constant':return p.anchor+shift
    gate=(b.vars@w[3:13])[:,None]
    if kind in ('element','wrong_choice'):gate=gate+b.items@w[13:]
    if perm is not None:
        if gate.size(1)==1:gate=gate[perm]
        else:gate=gate.gather(1,p.order)[perm].gather(1,p.inv)
    return p.anchor+shift*(2*torch.sigmoid(gate))
def pair_train(panels,kind,w0,allow_negative=False):
    # Emphasize decisions near the head. Symmetric pair weights keep the
    # population optimum at the true conditional log odds for unconstrained logits.
    ridge=np.r_[np.full(3,16.),np.full(len(w0)-3,6.)]
    mass=sum(float((p.priority*p.priority.gather(1,p.target[:,None])).sum()) for p in panels)
    mult=2*sum(len(p.uid) for p in panels)/mass
    def value(x):
        w=gpu(x).requires_grad_(True)
        total=0.
        for p in panels:
            sc=forecast(p,w,kind,kind=='wrong_choice')
            y=p.target[:,None]
            loss=(torch.nn.functional.softplus(sc-sc.gather(1,y))*p.priority*p.priority.gather(1,y)).sum()*mult
            loss.backward();total=total+loss.detach()
        return float(total)+.5*np.dot(x*ridge,x),w.grad.cpu().numpy()+ridge*x
    r=minimize(value,np.asarray(w0,float),method='L-BFGS-B',jac=True,
          bounds=[(-3 if allow_negative else 0,3)]*3+[(-3,3)]*(len(w0)-3),options={'ftol':1.e-9,'maxiter':60})
    return {'coef':r.x.tolist(),'objective':float(r.fun),'iterations':int(r.nit),'status':str(r.message)}
def fit_choice(tag,s):
    f=home/'choice_models'/tag/f'{s}.json'
    if f.exists():return json.loads(f.read_text())
    start=time.time();torch.cuda.reset_peak_memory_stats()
    tr=[load_choice(tag,s,d,j,True) for d,j in frames(tag,rm.folds[tag][1])]
    z={'through':max(int(p.day.max()) for p in tr)}
    for k,n in [('constant',0),('person',10),('element',16),('wrong_choice',16)]:
        z[k]=pair_train(tr,k,[.1]*3+[0.]*n)
    z.update(seconds=time.time()-start,peakMB=torch.cuda.max_memory_allocated()/1e6)
    print('fit',tag,s,round(z['seconds'],2),np.round(z['element']['coef'][:3],3),flush=True)
    f.parent.mkdir(exist_ok=True,parents=True);f.write_text(json.dumps(z,indent=1))
    return z
@torch.no_grad()
def apply_choice(test,s,z):
    tag,js=tests[test];tag='a18' if tag=='return' else tag
    coef={k:gpu(np.asarray(z[k]['coef'],'f')) for k in z if isinstance(z[k],dict)}
    for d,j in frames(tag,js):
        file=path(test,s,d,j,'choice')
        if file.exists():continue
        p=load_choice(tag,s,d,j,False);assert z['through']<p.cut
        res={}
        for k,c in coef.items():
            res[k]=rank(p,forecast(p,c,k,k=='wrong_choice'))
            if k!='wrong_choice':res[k+'_swap']=rank(p,forecast(p,c,k,True))
        live=p.cases[0].status.cpu().numpy()
        rng=np.random.default_rng(s*14+j+3123)
        indices=[np.flatnonzero(live==code) for code in np.unique(live)]
        groups={'element':[],'person':[]}
        for _ in range(32):
            ix=np.arange(len(live))
            for ii in indices:ix[ii]=rng.permutation(ii)
            for k in groups:groups[k].append(rank(p,forecast(p,coef[k],k,False,gpu(ix).long())))
        for k in groups:res[k+'_shuffle']=np.stack(groups[k])
        for nm,sel in [('ungated',slice(3,None)),('no_user',slice(3,13)),('no_item',slice(13,None))]:
            c=coef['element'].clone();c[sel]=0
            res[nm]=rank(p,forecast(p,c,'element'))
        file.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(file,**res)
    print('evaluation',test,s,flush=True)
if __name__=='__main__':
    for test in sys.argv[1:] or list(rm.folds):
        tag=tests[test][0]
        for s in seeds:apply_choice(test,s,fit_choice('a18' if tag=='return' else tag,s))
