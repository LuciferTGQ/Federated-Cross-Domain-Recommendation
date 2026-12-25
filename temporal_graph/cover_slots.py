"""Separate admission to the first 10 from ordering the admitted set.
Fit a probability-of-inclusion objective at j3. Keep all previous results.
"""
from cover_risk import *
K=10
def learn(v):
    use=v.label>=0
    x=v.x[use];mask=v.active[use]
    A=v.common[use].astype('d')
    y=v.label[use];ix=np.arange(len(y))
    z=v.scores[use].astype('d')
    # A rank-5 to rank-20 interval spans two logistic scale units on validation.
    temp=max(np.median(z[:,4]-z[:,19])/2,1.e-4)
    reg=np.array([.25,.25]+[.5]*7)
    def evaluate(w):
        u=expit(x@w-1.5);g=.65*u*mask
        s=(z+np.einsum('ns,nks->nk',g,A))/temp
        # Implicit threshold b: sum sigmoid(s_i - b) = K. Bounds enclose the unique root.
        mid=np.partition(s,-K,axis=1)[:,-K]
        lo=mid-36;hi=mid+np.log(s.shape[1])+1
        for _ in range(28):
            b=.5*(lo+hi)
            move=expit(s-b[:,None]).sum(1)>K
            lo=np.where(move,b,lo);hi=np.where(move,hi,b)
        h=expit(s-b[:,None])
        q=h*(1-h);weights=q/q.sum(1,keepdims=True).clip(min=1.e-40)
        val=np.logaddexp(0,b-s[ix,y]).sum()+.5*np.dot(reg*w,w)
        ds=(np.einsum('nk,nks->ns',weights,A)-A[ix,y])*((1-h[ix,y])/temp)[:,None]
        return val,np.einsum('ns,nsd->d',ds*g*(1-u),x)+reg*w
    opt=minimize(evaluate,np.zeros(x.shape[-1]),jac=True,method='L-BFGS-B')
    return dict(kind='common',params=opt.x.tolist(),temp=temp,ok=bool(opt.success),message=opt.message,n=int(len(y)))
def ranked(v,admit,order):
    # Within the two groups sort by 'order', with the same item tie break as the initial scorer.
    z=v.scores+admit
    chosen=np.lexsort((v.col,-z),axis=1)[:,:K]
    keep=np.zeros_like(z,dtype=bool)
    np.put_along_axis(keep,chosen,True,axis=1)
    scores=v.scores+order
    offset=np.ptp(scores,axis=1,keepdims=True)+1.
    return ranking(v,order+keep*offset)
def study(tag):
    for d in domains(tag):
        for s in seeds:
            out=pool/tag/(d+str(s)+'_slots.npz')
            if out.exists():continue
            fit=json.loads((pool/tag/(d+str(s)+'_risks.json')).read_text())
            adm=learn(panel(tag,d,s,3))
            rec={}
            for j in (4,5):
                for swap in (False,True):
                    v=panel(tag,d,s,j,swap)
                    order=apply(v,fit['joint'])[0];enter=apply(v,adm)[0]
                    zero=np.zeros_like(order)
                    rows={'split':ranked(v,enter,order),'admit':ranked(v,enter,zero),
                          'order':ranked(v,zero,order),'long':ranking(v,apply(v,fit['long'])[0])}
                    if not swap:
                        assert np.array_equal(rows['order'][1]<=10,v.local[1]<=10)
                        assert np.array_equal(rows['split'][1]<=10,rows['admit'][1]<=10)
                    for k,r in rows.items():rec[str(j)+'/'+k+('_swap' if swap else '')]=r
            np.savez(out,**rec)
            out.with_suffix('.json').write_text(json.dumps(adm,indent=1))
            print(tag,d,s,adm['ok'],adm['n'],flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:study(tag)
