"""Test composition order of receiver and outside neighborhoods.
L is the within-domain similarity graph, K comes from other domains. L@K can
serve users without their own matched identity. K@L smooths sparse local votes.
The supervised stage pools scalar gradients, never individual rating tables.
"""
import sys,time,json
import numpy as np
import torch
from ev_fit import tests,frames,path,cfg,read,gpu,rank,fit,rm,home,seeds
from ev_transport import cache
def corr(a,b):
    a=a-a.mean(1,keepdim=True);b=b-b.mean(1,keepdim=True)
    return torch.nn.functional.cosine_similarity(a,b,dim=1)
def load(tag,s,d,j,train):
    p=read(tag,s,d,j,train)
    t=rm.folds[tag][0]
    fitted=json.loads(cfg(tag,s).read_text())
    p.base1=p.anchor+fitted['local_knn']['coef'][0]*p.loc
    with np.load(cache(t,d,j,s)) as f:
        loc=dict(zip(f['uid'],range(len(f['uid']))))
        rows=np.asarray([loc[i] for i in p.uid])
        get=lambda k:gpu(f[k][rows].astype('f')).to(p.base1.dtype)
        p.ll=get('ll')
        for k,b in zip(['real','swap'],p.cases):
            b.lk=get(k+'_lk');b.kl=get(k+'_kl')
            b.input=torch.stack([torch.ones_like(p.age),
              1-2*p.rel,p.x[:,1],p.x[:,2],p.x[:,8],b.feat[:,5],b.feat[:,6],b.feat[:,7],
              corr(b.lk,b.kl),corr(p.loc,b.kl),corr(p.loc,b.lk),corr(p.r,b.raw),
              b.kl.std(1),b.lk.std(1)],1).clamp(-2,2)
            b.status=b.live.long()+2*(b.lk.abs().sum(1)>0).long()
    return p
def policy(p,k,w,wrong=False,perm=None):
    b=p.cases[int(wrong)]
    if k=='local2':return p.base1+w[0]*p.ll
    if k in ['lk','kl','direct']:
        return p.local2+w[0]*{'lk':b.lk,'kl':b.kl,'direct':b.raw}[k]
    residual=w[0]*b.raw+w[1]*b.lk+w[2]*b.kl
    if k in ['learn','wrong_fit','time']:
        gate=(p.age.sigmoid() if k=='time' else (b.input@w[3:]).sigmoid())
        if perm is not None:gate=gate[perm]
        residual=residual*gate[:,None]
    return p.local2+residual
def train(tag,s):
    fn=home/'order_models'/tag/f'{s}.json'
    if fn.exists():return json.loads(fn.read_text())
    start=time.time();torch.cuda.reset_peak_memory_stats()
    tr=[load(tag,s,d,j,True) for d,j in frames(tag,rm.folds[tag][1])]
    out={'through':max(int(p.day.max()) for p in tr),'n':sum(len(p.day) for p in tr)}
    for k in ('local2','direct','lk','kl','joint','time','learn','wrong_fit'):
        dim=1 if k in ('local2','direct','lk','kl') else 3
        extra=tr[0].cases[0].input.shape[1] if k in ('learn','wrong_fit') else 0
        out[k]=fit(tr,lambda p,w:policy(p,k,w,k=='wrong_fit'),[.1]*dim+[0.]*extra,
            np.asarray([16.]*dim+[6.]*extra),[(0.,3.)]*dim+[(-3.,3.)]*extra)
        if k=='local2':
            for p in tr:p.local2=policy(p,k,out[k]['coef'])
    out.update(seconds=time.time()-start,peakMB=torch.cuda.max_memory_allocated()/1e6)
    fn.parent.mkdir(exist_ok=True,parents=True);fn.write_text(json.dumps(out,indent=1))
    print('fit',tag,s,round(out['seconds'],2),np.round(out['joint']['coef'],4),flush=True)
    return out
@torch.no_grad()
def evaluate(test,s,w):
    tag,js=tests[test];tag='a18' if tag=='return' else tag
    coef={k:gpu(np.asarray(z['coef'],'f')) for k,z in w.items() if isinstance(z,dict)}
    for d,j in frames(tag,js):
        fn=path(test,s,d,j,'order')
        if fn.exists():continue
        p=load(tag,s,d,j,False);assert w['through']<p.cut
        p.local2=policy(p,'local2',coef['local2'])
        out={}
        for k,c in coef.items():
            out[k]=rank(p,policy(p,k,c,k=='wrong_fit'))
            if k not in ('local2','wrong_fit'):out[k+'_swap']=rank(p,policy(p,k,c,True))
        live=p.cases[0].status.cpu().numpy()
        g=np.random.default_rng(s*14+j+3123)
        indices=[np.flatnonzero(live==code) for code in np.unique(live)]
        rows=[]
        for rep in range(32):
            ix=np.arange(len(live))
            for ii in indices:ix[ii]=g.permutation(ii)
            rows.append(rank(p,policy(p,'learn',coef['learn'],False,gpu(ix).long())))
        out['learn_shuffle']=np.stack(rows)
        for i,name in enumerate(['direct','lk','kl']):
            c=coef['learn'].clone();c[i]=0
            out['without_'+name]=rank(p,policy(p,'learn',c))
        fn.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(fn,**out)
    print('test',test,s,flush=True)
if __name__=='__main__':
    for test in sys.argv[1:] or list(rm.folds):
        tag=tests[test][0]
        for s in seeds:evaluate(test,s,train('a18' if tag=='return' else tag,s))
