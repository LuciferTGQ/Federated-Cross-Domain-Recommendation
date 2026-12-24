"""Small out-of-domain replication on the two existing pilot panels, fixed seed 42."""
from pair_eval import *
import os
def trial():
    name=os.environ['SEQ_CORPUS']
    assert name in ('amazon3','shop')
    sets,total=setup()
    for head,mode in [('recent','fed'),('recent','silent'),('mean','fed')]:
        train_arm(sets,total,head,mode,42)
    runs={}
    u=[np.asarray([row[0] for row in records(d,'test')]) for d in dom]
    ids=np.unique(np.concatenate(u))
    query_ids=[np.searchsorted(ids,a) for a in u]
    all_scores={}
    for mode in ['stream','bagStream','recent_fed','recent_silent','mean_fed']:
        src=lookup(mode,42)
        rec=json.loads((src/('valid.json' if (src/'valid.json').exists() else 'done.json')).read_text())
        states=torch.load(src/'best.pt',map_location='cpu',weights_only=True)
        metrics_by_domain=[];ranks_d={}
        with torch.no_grad():
            for d,b,state in zip(dom,sets,states):
                m=SeqHCDR(b,mode) if mode in ['stream','bagStream'] else PairSeq(b,mode.split('_')[0])
                m=m.cuda().eval()
                m.load_state_dict(state)
                z=score(m,b,d,'test')
                x,_,c=b.s['test']
                r=ranks(z,x,c)
                ranks_d[d]=r
                metrics_by_domain.append(metrics(r))
                del m
        np.savez(folder/f'{mode}_test42.npz',**ranks_d)
        means=np.stack([a.mean(1) for a in metrics_by_domain])
        runs[mode]=dict(best=rec['best'],history=rec['history'],seconds=rec['seconds'],peakMB=rec['peakMB'],domain=means.tolist(),macro=means.mean(0).tolist())
        all_scores[mode]=metrics_by_domain
        print(name,mode,means.mean(0).round(4).flatten(),flush=True)
    paired={}
    for mode in ['stream','bagStream','recent_silent','mean_fed']:
        a=np.zeros((len(ids),3,2));count=np.zeros((len(ids),3,1))
        for i,ix in enumerate(query_ids):
            a[ix,i]=(all_scores['recent_fed'][i]-all_scores[mode][i])[:,:,0].T
            count[ix,i]=1
        rng=np.random.default_rng(7711)
        value=[]
        for _ in range(40):
            j=rng.integers(len(ids),size=(50,len(ids)))
            value.append((a[j].sum(1)/count[j].sum(1)).mean(1))
        paired['recent_fed-'+mode]=dict(mrr=(a.sum(0)/count.sum(0)).mean(0).tolist(),
                                         ci=np.percentile(np.concatenate(value),[2.5,97.5],axis=0).T.tolist())
    (dest/(name+'.json')).write_text(json.dumps(dict(seed=42,domains=dom,queries=[len(i) for i in u],runs=runs,paired=paired),indent=1))
if __name__=='__main__':trial()
