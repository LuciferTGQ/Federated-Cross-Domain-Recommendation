from core import *
def win(e,top):
    return (np.greater(e[:,:1],top)+.5*(e[:,:1]==top)).mean()
def analyze(scene):
    ds=scenes[scene]
    xs={d:train_matrix(data(scene,d)) for d in ds}
    views={d:source_view(x) for d,x in xs.items()}
    results={}
    for d,x in xs.items():
        pop,cos,net,e,r,delta=batch(scene,d,'valid',42)
        groups={}
        no=cos<=np.log(.03)+1e-5
        for i,s in enumerate(srcs(scene,d)):
            model=ItemEvidence(x,views[s])
            a=e[:,:,i]
            freq=x.sum(0).A1
            mass=freq/(freq+model.kappa)
            groups[s]=dict(kappa=float(model.kappa),shrink_median=float(np.median(mass)),auc=float(win(a,a[:,1:])),sd=float(a.std()),median_norm=float(np.median(np.linalg.norm(model.z,axis=1))))
        measures=[]
        for seed in seeds:
            pop,cos,net,e,r,delta=batch(scene,d,'valid',seed)
            top=np.argpartition(-r[:,1:],9,axis=1)[:,:10]+1
            rival=np.take_along_axis(delta,top,axis=1)
            first=(r>r[:,:1]).sum(1)+1
            final=(r+delta>(r+delta)[:,:1]).sum(1)+1
            near=(first<=50)
            match=(np.abs(pop-pop[:,:1])<.25)&(np.abs(r-r[:,:1])<.25)
            match[:,0]=False
            mask=match.any(1)
            equal=((delta[:,:1]>delta)+.5*(delta[:,:1]==delta))
            cross=(equal*match).sum(1)/match.sum(1).clip(1)
            # Log likelihood of the actual held-out candidate at different transfer strengths.
            likelihood=[]
            for t in (0.,.25,.5,1.,2.):
                p=softmax(r+t*delta,1)
                likelihood.append([float(np.log(p[:,0]).mean()),float(metric(r+t*delta)[:,0].mean())])
            inc=delta[:,0]-(softmax(r,1)*delta).sum(1)
            measures.append([win(delta,delta[:,1:]),win(delta,rival),win(delta[near],rival[near]),cross[mask].mean(),mask.mean(),
              ((final<=10)&(first>10)).sum(),((first<=10)&(final>10)).sum(),inc.mean(),delta.std(),*np.ravel(likelihood)])
        vals=np.mean(measures,axis=0)
        results[d]=dict(users=x.shape[0],items=x.shape[1],train=x.nnz,positive_has_local_path=float((~no[:,0]).mean()),negative_has_local_path=float((~no[:,1:]).mean()),positive_zero_train=float((pop[:,0]==0).mean()),sources=groups,
          diagnostics=rnd(vals[:9]),ll_mrr=rnd(vals[9:].reshape(-1,2)))
        print(d,'path/neg',np.round([1-no[:,0].mean(),1-no[:,1:].mean()],3),'kappa',np.round([v['kappa'] for v in groups.values()],1),'global/top10/near/match/coverage/in/out/grad/sd',vals[:9].round(3),'mrr',vals[10::2].round(3),flush=True)
    return results
if __name__=='__main__':
    dump('diagnostics.json',dict(columns='AUC, vs local top 10 negatives, same within local top 50 positives, matched pop and logit AUC, match coverage, entered, lost, log likelihood derivative, correction sd',grid=[0,.25,.5,1.,2.],scenes={s:analyze(s) for s in scenes}))
