"""Counterfactual tests of the fitted attention net. Keep all non-message histories and weights fixed."""
from pt_anchor import *
from copy import copy
@torch.no_grad()
def replay(tag,seed):
    dest=dst/f'{tag}_counter{seed}.json'
    root=store/tag/str(seed)
    bs,_=ready(tag=='expanded');_,ms,_=load(bs,tag=='expanded','recent_silent',seed)
    coeff=json.loads((pub/f'{tag}_recent_silent_{seed}_rolling.json').read_text())['coeff']
    report={4:{},5:{}};ranks_by={4:{},5:{}}
    for b,m in zip(bs,ms):
        m.requires_grad_(False);d=b.domain
        center=train_center(m,b)
        W=F.normalize(m.out.weight,dim=1)
        nets={}
        for arm in ['joint','scalar']:
            net=Anchor(m,arm).cuda()
            net.load_state_dict(torch.load(root/f'{d}_anch_{arm}.pt',map_location='cpu',weights_only=True))
            nets[arm]=net.eval()
        for j,part in [(4,'test'),(5,'later')]:
            q=inputs(b,j) if j==4 else current_data(b)
            q.path=store/'rich'/tag/(d+str(j))
            embedding(q,m,m.encode(b.frames[3]))
            real,swap=[evidence(b,q,k) for k in ['real','swap']]
            reverse=copy(real)
            flip=(q.pos[:,None]-torch.arange(q.x.size(1),device='cuda')).clamp_min(0)
            reverse.history=real.history.gather(1,flip[:,:,None].expand(-1,-1,2))*(q.x<b.n)[:,:,None]
            net=nets['joint']
            active=real.info[:,:,1]>0
            delta,alpha=net(m,q,real,slice(None))
            flat=(alpha*active).sum(0)/active.sum(0).clamp_min(1)
            track=defaultdict(list)
            for sl,z in predict_batches(m,b,part):
                prior=full_prior(b,part,sl) if j==4 else later_prior(b,part,sl)
                baseline=prior+coeff[d]['local']*(z-center)
                def record(name,s):track[name].append(ranks(s,q.x[sl],q.c[sl]))
                record('base',baseline)
                shift=delta[sl]@W.T
                rev,g=net(m,q,reverse,sl)
                v,w=list(lift(real,sl)),list(lift(swap,sl))
                def add(z,beta,terms=v):return z+sum(beta[:,k:k+1]*t for k,t in enumerate(terms))
                record('joint',add(baseline+shift,alpha[sl]))
                record('mean_gate',add(baseline+shift,flat[None,:]))
                record('reverse',add(baseline+rev@W.T,g))
                record('no_attention',add(baseline,alpha[sl]))
                strengths=nets['scalar'].offset.sigmoid()[None,:]
                record('scalar',add(baseline,strengths))
                record('wrong',add(baseline,strengths,w))
            vals={k:np.concatenate(v,1) for k,v in track.items()}
            report[j][d]=dict(scores={k:metrics(r).mean(1).tolist() for k,r in vals.items()},average=flat.tolist(),
                            std=[float(alpha[:,i][active[:,i]].std()) for i in (0,1)])
            vals.update(id=b.gids[q.user].cpu().numpy(),overlap=active.any(1).cpu().numpy())
            ranks_by[j].update({d+'/'+k:v for k,v in vals.items()})
            del q,real,reverse,swap
    for j in [4,5]:
        np.savez(root/f'counter{j}.npz',**ranks_by[j])
        print(tag,seed,j,{k:round(float(np.mean([v['scores'][k][1][0] for v in report[j].values()])),5) for k in track},flush=True)
    dest.write_text(json.dumps(report,indent=1))
if __name__=='__main__':
    for t in sys.argv[1:]:
        for s in [42,2026,2027]:replay(t,s);gc.collect()
