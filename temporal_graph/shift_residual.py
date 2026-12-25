"""Transfer as a residual to the stronger personalized local model. Train solely on j3."""
from shift_fit import *
def local_params(tag,s,d):
    record=json.loads((root/tag/str(s)/f'{d}_models.json').read_text())['3']['fit']
    return {k:f(v['params']) for k,v in record.items()}
def gate(p,k,w):
    # As the recent target evidence decays, grant more latitude to a qualified source.
    if k=='fixed':return p.active*.65*torch.sigmoid(w-1.65)
    F=p.feat
    x=torch.stack([F[:,:,1]-.5,F[:,:,2]-1,F[:,:,3],F[:,:,5]-.5],2)
    if k!='quality':
        x=torch.cat([x,F[:,:,4:5],F[:,:,6:]-.5],2)
    g=.65*torch.sigmoid(w[:2]-1.65+x@w[2:])*p.active
    if k=='guard':
        # Prior effective evidence: two prompt, compatible histories share influence,
        # a stale target gives up more. Protect the output against weak contradicting votes.
        ratio=(.5+F[:,:,7])*(.5+F[:,:,5])*(.5+F[:,:,6])
        g=g*ratio.clamp_max(1.)
    return g
def learn(p,k,local):
    n={'fixed':2,'quality':6,'joint':9,'guard':9}[k]
    reg=f([1.,1.]+[2.]*(n-2))
    base=local
    def loss(x):
        w=f(x).requires_grad_()
        g=gate(p,k,w)
        a=base+torch.bmm(p.evidence,g[:,:,None]).squeeze(2)
        z=p.logmass+a[:,1:]
        full=torch.logsumexp(z,1)-a[:,0]
        top=(torch.logsumexp(z[:,:64],1)-a[:,0])*p.hit
        v=full.sum()+.25*top.sum()/p.hit.float().mean().clamp_min(.05)+.5*(reg*w.square()).sum()
        v.backward()
        return float(v),w.grad.cpu().numpy().astype('d')
    sol=minimize(loss,np.zeros(n),method='L-BFGS-B',jac=True,options={'maxiter':45,'ftol':2e-8})
    return f(sol.x)
@torch.no_grad()
def evaluate(p,sw,record,nets):
    from collections import defaultdict
    buf=defaultdict(list)
    a=model(p,'local',record['local'])[0]
    gates={k:gate(p,k,w) for k,w in nets.items()}
    gates['original']=model(p,'joint',record['joint'])[1]
    gates['swapped']=gate(sw,'joint',nets['joint'])
    gates['orig_swap']=model(sw,'joint',record['joint'])[1]
    for sl in batches(p.n):
        base=gpu(np.array(p.base[sl]));local=base+a[sl]@p.item.T
        def add(k,s):buf[k].append(ranks(s,p,sl))
        add('local',local);add('base',base)
        for u in [p,sw]:
            x,y=signals(u,sl)
            for k,g in gates.items():
                if (u is sw)==(k in ('swapped','orig_swap')):
                    add(k,local+g[sl,0:1]*x+g[sl,1:2]*y)
    rec={k:torch.cat(v,1).cpu().numpy() for k,v in buf.items()}
    rec.update(id=p.uid,active=p.active.any(1).cpu().numpy(),gap=p.gap,joint_gate=gates['joint'].cpu().numpy())
    return rec
def run(tag,s):
    begin=time.time();home=root/tag/str(s)
    for d in domains(tag):
        dest=home/(d+'_residual.npz')
        if dest.exists():continue
        r=local_params(tag,s,d)
        p=panel(tag,d,3,s);make_fit(p)
        local=delta(p,'local',r['local'])
        nets={k:learn(p,k,local) for k in ['fixed','quality','joint','guard']}
        del p
        save={}
        for j in [4,5]:
            p=panel(tag,d,j,s);sw=panel(tag,d,j,s,True)
            rec=evaluate(p,sw,r,nets)
            save.update({str(j)+'/'+k:v for k,v in rec.items()})
            print(tag,s,d,j,'local joint',np.round([metrics(rec[k][1]).mean(0) for k in ['local','joint']],4).tolist(),round(time.time()-begin,1),flush=True)
            del p,sw
        np.savez(dest,**save)
        (home/(d+'_residual_models.json')).write_text(json.dumps({k:v.cpu().numpy().tolist() for k,v in nets.items()},indent=1))
if __name__=='__main__':
    for arg in sys.argv[1:]:
        tag,s=arg.split(':');run(tag,int(s))
