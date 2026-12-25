"""Recalibrate the recent local and external retrieval channels without changing the encoder."""
from shift_fit import *
def setup(tag,d,j,seed,wrong=False):
    p=panel(tag,d,j,seed,wrong)
    b=root/tag/'recent'/(d+str(j))
    # The old, longer source representation is an additional controlled alternative.
    lifts=[];features=[]
    for name in ['local',*[(('swap' if wrong else 'real')+str(i)) for i in range(2)]]:
        z=np.load(b/(name+'.npz'))
        mat=sp.csr_matrix((z['values'],z['index'],z['offset']),shape=(p.n,len(p.item)))
        lifts.append((mat,f(z['confidence']),f(z['pi'])))
        if name=='local':continue
        features.append(np.column_stack([z['confidence']-.5,np.log1p(z['eff'])/2-1,
                     np.tanh(z['agree']*2),np.tanh(z['change']*2)]))
    t=f(np.stack(features,1))
    # Reliability, agreement and recent changes. No activity is inferred from a future label.
    p.quality=torch.cat([t[:,:,:3],p.feat[:,:,5:6]-.5,t[:,:,3:],p.feat[:,:,6:]-.5],2)
    p.allpast=p.feat[:,:,1:].clone()
    p.allpast[:,:,[0,1,4,5,6]]-=.5
    p.lifts=lifts+p.lifts
    return p
def solve(parts,k):
    # Fit the local path first and keep it unchanged for all transfer tests.
    size=dict(local=7,flat=2,quality=6,joint=9,history=9)[k]
    ridge=f([12.]*6+[5.] if k=='local' else [1.,1.]+[3.]*(size-2))
    def loss(x):
        w=f(x).requires_grad_()
        val=.5*(w.square()*ridge).sum()
        for p,take in parts:
            if k=='local':
                a=p.attributes@w[:6]+torch.sigmoid(w[6]-1)*p.evidence[:,:,0]
            else:
                g=strength(k,p,w)
                v=p.evidence[:,:,3:5] if k=='history' else p.evidence[:,:,1:3]
                a=p.offset+torch.bmm(v,g[:,:,None]).squeeze(2)
            z=p.logmass+a[:,1:]
            full=torch.logsumexp(z,1)-a[:,0]
            top=(torch.logsumexp(z[:,:64],1)-a[:,0])*p.hit
            val=val+full[take].sum()+.25*top[take].sum()/p.hit[take].float().mean().clamp_min(.05)
        val.backward()
        return float(val),w.grad.cpu().numpy().astype('d')
    opt=minimize(loss,np.zeros(size),method='L-BFGS-B',jac=True,options={'maxiter':45,'ftol':2.e-8})
    return f(opt.x)
def strength(k,p,w):
    F=p.allpast if k=='history' else p.quality
    z=w[:2]-1.65
    if k!='flat':z=z+F[:,:,:len(w)-2]@w[2:]
    return .65*torch.sigmoid(z)*p.active
def learn(parts):
    nets={'local':solve(parts,'local')};w=nets['local']
    for p,_ in parts:p.offset=p.attributes@w[:6]+torch.sigmoid(w[6]-1)*p.evidence[:,:,0]
    for k in ('flat','quality','joint','history'):nets[k]=solve(parts,k)
    return nets
@torch.no_grad()
def predict(p,nets,swap):
    from collections import defaultdict
    out=defaultdict(list)
    w=nets['local']
    gates={k:strength(k,p,v) for k,v in nets.items() if k!='local'}
    for sl in batches(p.n):
        base=gpu(np.array(p.base[sl]))
        local,a,b,u,v=signals(p,sl)
        pop=base+(p.item@w[:6])[None,:]
        local=pop+torch.sigmoid(w[6]-1)*local
        def add(key,t):out[key].append(ranks(t,p,sl))
        add('base',base);add('local',local);add('trend',pop)
        for k,g in gates.items():
            l,r=(u,v) if k=='history' else (a,b)
            add(k,local+g[sl,0:1]*l+g[sl,1:]*r)
        if swap is not None:
            _,l,r,*_=signals(swap,sl)
            g=strength('joint',swap,nets['joint'])
            add('swapped',local+g[sl,0:1]*l+g[sl,1:]*r)
    obs={k:torch.cat(v,1).cpu().numpy() for k,v in out.items()}
    obs.update(id=p.uid,active=p.active.any(1).cpu().numpy(),gap=p.gap,joint_gate=gates['joint'].cpu().numpy())
    return obs
def run_peer(tag,s):
    begin=time.time();home=root/tag/str(s)
    for d in domains(tag):
        dest=home/(d+'_peer.npz')
        if dest.exists():continue
        va=setup(tag,d,3,s)
        make_fit(va);parts=[(va,slice(None))]
        model=learn(parts)
        save={};report={}
        for j,key in [(4,'4'),(5,'5'),(5,'pooled')]:
            if key=='pooled':
                past=setup(tag,d,4,s)
                make_fit(past)
                use=gpu(np.flatnonzero(dates(tag,d,4)[1]<cut(tag,5)))
                model=learn([*parts,(past,use)])
                del past
            p=setup(tag,d,j,s)
            swap=setup(tag,d,j,s,True)
            rec=predict(p,model,swap)
            save.update({key+'/'+k:v for k,v in rec.items()})
            report[key]={k:v.cpu().numpy().tolist() for k,v in model.items()}
            print(tag,s,d,key,'local joint',np.round([metrics(rec[k][1]).mean(0) for k in ['local','joint']],4).tolist(),round(time.time()-begin,1),flush=True)
            del p,swap
        np.savez(dest,**save)
        (home/(d+'_peer_models.json')).write_text(json.dumps(report,indent=1))
        del parts,va
    print('peak MB',round(torch.cuda.max_memory_allocated()/1.e6),round(time.time()-begin,1))
if __name__=='__main__':
    for arg in sys.argv[1:]:
        tag,s=arg.split(':');run_peer(tag,int(s))
