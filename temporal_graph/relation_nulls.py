"""Additional frozen-score controls on the annual relation variant, no test-time fitting."""
from relation_rolling import *
from relation_forward import profiles
from relation_edges import shuffled
from relation_report import estimate
R=8
def variants(ds,b,ids):
    ops=source_ops(b,4,forward=True);result={}
    folder=out/b.tag/(b.domain+'4')
    for s,(inv,k,e,prior) in ops.items():
        ab=np.load(folder/(s+'ids.npz'));a,o=ab['a'],ab['b']
        y=ds[b.domain][2];starts=ds[s][1]
        who=np.concatenate([np.flatnonzero((np.diff(starts[t][o].indptr)>0)&(np.diff(y[t][a].indptr)>0)) for t in [1,2,3]])
        assert len(who)==k.shape[1]
        # Calendar placebo, keep the same peer's labels and number of active years.
        r=np.argsort(who,kind='stable')
        groups=np.split(r,np.flatnonzero(np.diff(who[r]))+1)
        shift=np.arange(len(r))
        for g in groups:
            if len(g)>1:shift[g]=np.roll(g,1)
        result[s]={'year':(inv,k,e[shift],prior)}
        now=ds[s][3][1][o];before=starts[3][o]
        extra=(now-before).maximum(0).tocsr();extra.eliminate_zeros()
        strata=2*np.diff(now.indptr)+(np.diff(extra.indptr)>0)
        ix=np.unique(inv[ids]);ix=ix[ix>=0]
        lookup=np.full(len(inv),-1,'i');lookup[a[ix]]=np.arange(len(ix))
        for seed in range(R):
            p=shuffled(strata,np.random.default_rng(seed+7000))
            m=k[p[ix]].tocsr()
            row=np.repeat(ix,np.diff(m.indptr));selfedge=who[m.indices]==row
            gone=np.bincount(np.repeat(np.arange(len(ix)),np.diff(m.indptr))[selfedge],weights=m.data[selfedge],minlength=len(ix))
            m.data[selfedge]=0;m.eliminate_zeros()
            m=(sp.diags(1/np.maximum(1-gone,1e-5).astype('f'))@m).tocsr()
            result[s]['perm'+str(seed)]=(lookup,m,e,prior)
    return result
@torch.no_grad()
def trial(tag,seeds):
    big=tag=='expanded';bs,_=ready(big)
    ds=dict(profiles(tag,data(big)))
    names=['year']+['perm'+str(i) for i in range(R)]
    scores=defaultdict(list);accounts=[];per_seed={}
    for i,b in enumerate(bs):
        d=b.domain;ids=b.indices['test'].cpu().numpy()
        b.h.append(ds[d][3][1])
        accounts.append(b.gids.cpu().numpy()[ids])
        nulls=variants(ds,b,ids)
        collect=defaultdict(list)
        for s in seeds:
            p=out/tag/f'recent_silent_{s}'
            m=create(b,'recent_silent',big)
            src=p if big else old/'pairing'/p.name
            state=torch.load(src/'best.pt',map_location='cpu',weights_only=True)[i]
            m.load_state_dict(state);m.eval();ctr=train_center(m,b)
            ref=np.load(p/'joint.npz')
            coeff=json.loads((pub/f'{tag}_recent_silent_{s}_joint.json').read_text())['coeff'][d]
            x,_,c=b.s['test'];store=defaultdict(list)
            for sl,z in predict_batches(m,b,'test'):
                base=time_prior(b,'test',sl)+coeff['neural']*(z-ctr)
                for name in names:
                    y=base.clone()
                    for src,terms in nulls.items():
                        y.add_(signal(terms[name],ids[sl]),alpha=coeff['weights'][src])
                    store[name].append(ranks(y,x[sl],c[sl]))
            row={k:np.concatenate(a,1) for k,a in store.items()}
            np.savez(p/(d+'_joint_nulls.npz'),**row)
            for key in ['real','local']:row[key]=ref[d+'/'+key]
            for key,a in row.items():collect[key].append(100/a)
            print(tag,d,s,'full',np.round([np.mean(100/row[n][1]) for n in ['local','real','year']],5),flush=True)
            del m,ctr,state
        for key,arr in collect.items():scores[key].append(np.mean(arr,0))
        del nulls
    scores['placebo']=[np.mean([scores[k][i] for k in names[1:]],0) for i in range(3)]
    diffs={'real-'+n:(scores['real'],scores[n]) for n in ('local','placebo','year')}
    answer=dict(dataset=tag,seeds=seeds,domains=list(ds),times=R,
                mean={key:np.mean([r.mean(1) for r in v],0).tolist() for key,v in scores.items()},
                ci=estimate(diffs,accounts,[np.ones(len(q),bool) for q in accounts]))
    (pub/(tag+'_nulls.json')).write_text(json.dumps(answer,indent=1))
if __name__=='__main__':trial(sys.argv[1],list(map(int,sys.argv[2].split(','))))
