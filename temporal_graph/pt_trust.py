"""Client-side trust from out-of-period score gradients; no test-time weight fitting."""
from pt_checkyear import *
from scipy.optimize import minimize
def get(b,j,context='thin',wrong=False):
    q=current_data(b) if j==5 else inputs(b,j)
    if context=='rich':q.path=store/'rich'/b.tag/(b.domain+str(j))
    e=evidence(b,q,'swap' if wrong else 'real')
    # Is the same peer signal consistent with actual known target items?
    # Center and scale by the typical agreement for active accounts at the current date, without targets.
    a=e.info[:,:,3]
    mask=e.info[:,:,1]>0
    n=mask.sum(0).clamp_min(1)
    m=(a*mask).sum(0)/n
    scale=torch.sqrt(((a-m).square()*mask).sum(0)/n).clamp_min(.15)
    e.z=((a-m)/scale).clamp(-2.,2.).sigmoid()
    return q,e

def moments(s,y,v):
    # Gradient of conditional log likelihood and per-example Fisher information at zero transfer.
    mass=s.softmax(1)
    g=[];h=[]
    for a in v:
        mu=(mass*a).sum(1)
        g.append(a.gather(1,y[:,None])[:,0]-mu)
        h.append(((mass*a)*a).sum(1)-mu.square())
    return torch.stack(g,1),torch.stack(h,1).clamp_min(0)

def estimate_weights(stats,method):
    # Mixture of a high-history-agreement and low-agreement coefficient;
    # ridge on their difference shrinks toward a shared strength.
    flat=method=='scalar'
    robust=method=='stable'
    all_stats={};weights=[]
    for i in range(2):
        rec=[]
        for j,(g,h,z) in enumerate(stats):
            u=z[:,i]
            a=np.stack([1-u,u],1) if not flat else np.ones((len(u),1))
            f=g[:,i,None]*a
            grad=f.sum(0)
            se=np.sqrt((f**2).sum(0))
            curv=a.T@(h[:,i,None]*a)
            rec.append((grad,se,curv))
        prior=sum(t[0] for t in rec[:2])
        grad,se,H=rec[2]
        rhs=grad-se if robust else grad
        if robust:rhs=np.where(prior>0,rhs,0.)
        p=len(rhs);H=H+4*np.eye(p)/p
        if p==2:H=H+2*np.array([[1,-1],[-1,1]])
        ans=minimize(lambda x:(.5*x@H@x-rhs@x,H@x-rhs),np.zeros(p),jac=True,
            bounds=[(0.,1.)]*p,method='L-BFGS-B')
        w=ans.x if p==2 else np.repeat(ans.x,2)
        all_stats[str(i)]=dict(train_gradient=prior.tolist(),validation_gradient=grad.tolist(),noise=se.tolist(),weights=w.tolist())
        weights.append(w)
    return gpu(np.asarray(weights,'f')),all_stats

def factors(e,theta,sl):
    w=e.z[sl]
    return (1-w)*theta[:,0]+w*theta[:,1]

@torch.no_grad()
def trial(tag,seed):
    big=tag=='expanded';root=store/tag/str(seed);t=time.time()
    dest=dst/f'{tag}_risk{seed}.json'
    if dest.exists() and (root/'risk5.npz').exists():return
    bs,_=ready(big)
    _,ms,_=load(bs,big,'recent_silent',seed)
    coef=json.loads((pub/f'{tag}_recent_silent_{seed}_rolling.json').read_text())['coeff']
    allrows={4:{},5:{}};outputs={4:{},5:{}};fits={}
    for b,m in zip(bs,ms):
        d=b.domain;center=train_center(m,b);a=coef[d]['local']
        contexts=['thin','rich']
        stats={k:[] for k in contexts};fits[d]={}
        for j in [1,2,3]:
            data={k:get(b,j,k) for k in contexts}
            q=data['thin'][0];tmp=defaultdict(list)
            if j<3:
                for k,(_,e) in data.items():
                    y=torch.zeros(len(q.x),dtype=torch.long,device='cuda')
                    g,h=moments(q.base,y,e.target)
                    stats[k].append(tuple(x.cpu().numpy().astype('d') for x in [g,h,e.z]))
            else:
                for sl,z in predict_batches(m,b,'valid'):
                    base=full_prior(b,'valid',sl)+a*(z-center)
                    x=q.x[sl];r,l=torch.where(x<b.n);base[r,x[r,l]]=-torch.inf
                    for k,(_,e) in data.items():
                        g,h=moments(base,q.c[sl,0],list(lift(e,sl)))
                        tmp[k].append(torch.stack([g,h,e.z[sl]],2).cpu().numpy())
                for k in contexts:
                    stats[k].append(tuple(np.concatenate(tmp[k]).astype('d').transpose(2,0,1)))
        coefficients={}
        methods=['scalar','personal','stable']
        for k in contexts:
            for method in methods:
                name=k+'_'+method
                coefficients[name],fits[d][name]=estimate_weights(stats[k],method)
        for j,part in [(4,'test'),(5,'later')]:
            data={k:get(b,j,k) for k in contexts}
            q,e0=data['thin']
            _,wrong=get(b,j,'rich',True)
            track=defaultdict(list);diag=defaultdict(list)
            for sl,z in predict_batches(m,b,part):
                base=(full_prior(b,part,sl) if j==4 else later_prior(b,part,sl))+a*(z-center)
                def score(name,y):
                    track[name].append(ranks(y,q.x[sl],q.c[sl]))
                score('base',base)
                for k,e in [('thin',e0),('rich',data['rich'][1]),('wrong',wrong)]:
                    signals=list(lift(e,sl))
                    for method in methods:
                        w=factors(e,coefficients[('rich' if k=='wrong' else k)+'_'+method],sl)
                        v=base+w[:,0:1]*signals[0]+w[:,1:2]*signals[1]
                        score(k+'_'+method,v)
                        if k=='rich' and method=='personal':
                            for i in (0,1):score('source'+str(i),base+w[:,i:i+1]*signals[i])
                        if k!='wrong':diag[k+'_'+method].append(w.cpu().numpy())
            z={k:np.concatenate(v,1) for k,v in track.items()}
            outputs[j][d]={k:metrics(v).mean(1).tolist() for k,v in z.items()}
            z['id']=b.gids[q.user].cpu().numpy()
            z['overlap']=(e0.info[:,:,1].sum(1)>0).cpu().numpy()
            z.update({k+'_coeff':np.concatenate(v) for k,v in diag.items()})
            allrows[j].update({d+'/'+k:v for k,v in z.items()})
            print(tag,seed,d,j,{k:round(v[1][0],5) for k,v in outputs[j][d].items() if k in ['base','thin_personal','rich_scalar','rich_personal','rich_stable']},int(time.time()-t),flush=True)
            del data,q,e0,wrong
    result=dict(dataset=tag,seed=seed,fit=fits,eval={})
    for j in [4,5]:
        np.savez(root/f'risk{j}.npz',**allrows[j])
        macro={k:np.mean([v[k] for v in outputs[j].values()],0).tolist() for k in outputs[j][d]}
        result['eval'][j]=dict(test=outputs[j],macro=macro)
        print(tag,seed,j,{k:round(v[1][0],4) for k,v in macro.items()},flush=True)
    result['seconds']=time.time()-t
    dest.write_text(json.dumps(result,indent=1))
if __name__=='__main__':
    for task in sys.argv[1:]:
        tag,r=task.split(':');trial(tag,int(r));gc.collect()
