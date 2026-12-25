"""No refit of the previous annual peer rule. Independently replace either sender."""
from pt_checkyear import *
from relation_forward import broadcast,profiles
from relation_edges import data as domain_data
def yearly(tag,ds,d):
    root=store/tag/(d+'5')
    u,_,y,history=ds[d]
    ops={};wrong={}
    now=sp.load_npz(root/'h.npz')
    step=(now-history[1]).maximum(0).tocsr();step.eliminate_zeros()
    outcomes=y+[step]
    for s,(v,before,_,hs) in ds.items():
        if s==d:continue
        matches=np.load(root/(s+'ids.npz'))
        a=matches['a'];b=matches['b']
        x=sp.load_npz(store/tag/(s+'5')/'h.npz')[b]
        starts=before+[hs[1]];sy=[];ty=[];rows=[]
        assert np.array_equal(u[a],v[b])
        for t in [2,3,4]:
            source=starts[t][b];target=outcomes[t][a]
            ok=np.flatnonzero((np.diff(source.indptr)>0)&(np.diff(target.indptr)>0))
            sy.append(source[ok]);ty.append(target[ok]);rows.append(ok)
        peer=sp.vstack(sy);origin=np.concatenate(rows)
        label=sp.vstack(ty)
        inv=np.full(len(u),-1,'i');inv[a]=np.arange(len(a))
        T=sp.diags(1/np.maximum(1,np.diff(label.indptr)).astype('f'))@label
        prior=gpu(T.sum(0).A1/len(a))
        for dest,key in [(ops,np.arange(len(a))),(wrong,matches['p'])]:
            dest[s]=(inv,broadcast(x,peer,origin,key),T,prior)
    return ops,wrong
@torch.no_grad()
def main(tag):
    big=tag=='expanded';bs,_=ready(big)
    ds=dict(profiles(tag,domain_data(big)))
    seeds=[42,2026,2027]
    banks={s:{} for s in seeds}
    report={}
    for i,b in enumerate(bs):
        d=b.domain
        q=current_data(b);u=q.user.cpu().numpy()
        ops,wrong=yearly(tag,ds,d)
        for s in seeds:
            root=out/tag/f'recent_silent_{s}' if big else old/'pairing'/f'recent_silent_{s}'
            m=create(b,'recent_silent',big)
            m.load_state_dict(torch.load(root/'best.pt',map_location='cpu',weights_only=True)[i]);m.eval()
            center=train_center(m,b)
            coef=json.loads((pub/f'{tag}_recent_silent_{s}_joint.json').read_text())['coeff'][d]
            track=defaultdict(list)
            for sl,z in predict_batches(m,b,'later'):
                t=later_prior(b,'later',sl)
                base=t+coef['local']*(z-center)
                fit=t+coef['neural']*(z-center)
                def add(name,y):track[name].append(ranks(y,q.x[sl],q.c[sl]))
                add('base',base);add('cut',fit)
                for pack,k in [(ops,'real'),(wrong,'wrong')]:
                    result=fit.clone()
                    for idx,(src,op) in enumerate(pack.items()):
                        f=signal(op,u[sl])
                        result.add_(f,alpha=coef['weights'][src])
                        if k=='real':add('source'+str(idx),fit+coef['weights'][src]*f)
                    add(k,result)
            summary={k:np.concatenate(v,1) for k,v in track.items()}
            banks[s].update({d+'/'+k:v for k,v in summary.items()})
            banks[s][d+'/id']=b.gids[q.user].cpu().numpy()
            banks[s][d+'/overlap']=np.logical_or.reduce([r[0][u]>=0 for r in ops.values()])
            report.setdefault(d,{})[s]={k:metrics(v).mean(1).tolist() for k,v in summary.items()}
            print(tag,d,s,[round(report[d][s][k][1][0],4) for k in ['base','real','wrong']],flush=True)
            del m
    for s in seeds:np.savez(store/tag/str(s)/'annual5.npz',**banks[s])
    (dst/(tag+'_annual5.json')).write_text(json.dumps(report,indent=1))
if __name__=='__main__':
    for key in sys.argv[1:]:main(key)
