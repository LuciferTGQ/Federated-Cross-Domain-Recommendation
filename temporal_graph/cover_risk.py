"""Conditional transfer on a fixed local top 128. Fit using pre-test relevance only.
The conservative score is zero when the two causal sources of evidence disagree.
"""
from shift_drift import *
from scipy.optimize import minimize
from scipy.special import expit,softmax,logsumexp
from types import SimpleNamespace
import time
pool=Path('private/coverage/head')
def panel(tag,d,s,j,wrong=False):
    p=pool/tag/(d+str(j));name='swap' if wrong else 'real'
    with np.load(p/(str(s)+'.npz')) as z,np.load(p/(name+'.npz')) as v:
        scores=z['logits']
        # long = earlier retrieval with a long source history. recent = date-weighted source retrieval.
        recent,long=np.split(z[name],2,axis=2)
        common=np.where(recent*long>0,np.sign(recent)*np.minimum(abs(recent),abs(long)),0.)
        short=v['quality'];old=v['long']
        ctx=.5*(short+old[:,:,[0,1,2,4,3,5,6]])
        # The activity gate and centered context use only the prefix and messages.
        group=np.broadcast_to(np.eye(2),(len(scores),2,2))
        x=np.concatenate((group,ctx),2)
        return SimpleNamespace(scores=scores,label=z['label'],x=x,active=v['act'],uid=v['ids'],gap=v['gap'],
            mean=(recent+long)*.5,common=common,orig=long,short=recent,col=z['cols'],
            local=z['local'] if j>3 else None,sample=z['sample_head'] if j>3 else None)
def train(v,kind='common',context=True,risk=True):
    # Only cases where the label is among the local top 128 contribute to this conditional likelihood.
    use=v.label>=0
    y=v.label[use];ix=np.arange(len(y))
    z=v.scores[use].astype('d')
    A=getattr(v,kind)[use].astype('d')
    X=v.x[use,:,:9 if context else 2]
    active=v.active[use]
    resid=A[ix,y]-np.einsum('ij,ijk->ik',softmax(z,axis=1),A)
    reg=np.array([.25,.25]+[.5]*(X.shape[-1]-2))
    def fit(w):
        u=expit(X@w-1.5)
        g=.65*u*active
        score=z+np.einsum('ns,nks->nk',g,A)
        diff=logsumexp(score,axis=1)-score[ix,y]
        val=diff.sum()+.5*np.dot(reg*w,w)
        ds=np.einsum('ij,ijk->ik',softmax(score,axis=1),A)-A[ix,y]
        if risk:
            # A first-order L2 penalty for the user-level first-order gain of the whole message.
            value=(resid*g).sum(1);scale=np.sqrt(value@value+1.e-10)
            val+=scale
            ds+=resid*value[:,None]/scale
        return val,np.einsum('ns,nsd->d',ds*g*(1-u),X)+reg*w
    res=minimize(fit,np.zeros(X.shape[2]),jac=True,method='L-BFGS-B')
    se=np.sqrt((resid**2).sum(0))
    return dict(kind=kind,risk=risk,items=len(y),params=res.x.tolist(),gain=resid.sum(0).tolist(),
                noise=se.tolist(),ok=bool(res.success))
def apply(v,r):
    a=np.array(r['params']);g=.65*expit(v.x[:,:,:len(a)]@a-1.5)*v.active
    return np.einsum('ns,nks->nk',g,getattr(v,r['kind'])),g
def ranking(v,e):
    # Nothing outside the local head can change rank. Candidate ties follow the original item order.
    ranks=v.local.copy()
    take=np.flatnonzero(v.label>=0)
    scores=(v.scores[take]+e[take]);items=v.col[take]
    pos=v.label[take,None]
    ref=np.take_along_axis(scores,pos,axis=1)
    win=(scores>ref)|((scores==ref)&(items<np.take_along_axis(items,pos,axis=1)))
    ranks[1,take]=1+win.sum(1)
    ranks[0,take]=1+(win&v.sample[take]).sum(1)
    return ranks
def run(tag):
    for d in domains(tag):
        for s in seeds:
            path=pool/tag/(d+str(s)+'_risks.npz')
            if path.exists() and path.with_suffix('.json').exists():continue
            v=panel(tag,d,s,3)
            trials={'long':train(v,'orig',True,False),'recent':train(v,'short',True,False),
                'mean':train(v,'mean',True,False),'consensus':train(v,'common',True,False),
                'fixed':train(v,'common',False,True),'joint':train(v),
                'risk_mean':train(v,'mean',True,True)}
            obs={}
            for j in (4,5):
                v=panel(tag,d,s,j)
                q=panel(tag,d,s,j,True)
                assert np.array_equal(v.uid,q.uid)
                rec=dict(id=v.uid,local=v.local,gap=v.gap,active=v.active.sum(1)>0)
                for k,r in trials.items():
                    e,g=apply(v,r);rec[k]=ranking(v,e)
                    if k=='joint':rec['joint_gate']=g
                rec['swapped']=ranking(q,apply(q,trials['joint'])[0])
                rec['mean_swap']=ranking(q,apply(q,trials['risk_mean'])[0])
                before=ranking(v,np.zeros_like(v.scores))
                assert np.array_equal(v.local,before),(tag,d,s,j,int((before!=v.local).sum()))
                obs.update({str(j)+'/'+key:x for key,x in rec.items()})
            np.savez(path,**obs)
            path.with_suffix('.json').write_text(json.dumps(trials,indent=1))
        print(tag,d,'ok',flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:run(tag)
