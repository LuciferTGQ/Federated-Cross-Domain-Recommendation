"""Order, trend, matched no-communication, and a federated low-dimensional temporal rule."""
from readout import *
import csv
from collections import defaultdict
seeds=[42,2026,2027] if corp=='douban' else [42]
def fit_extra():
    # The contribution rule is estimated from 4 disjoint training-only folds.
    # Compare the local rule to equally mixed local and source rules on each held-out fold.
    coeff=json.loads((out/'weights.json').read_text())
    extra={'popular':[0],'trend':[0,1],'last':[0,2,4],'arrows':[0,2,3],'dated':[0,1,2]}
    cols=sets['direction']
    sizes=np.array([len(features(d,'train')) for d in dom])
    local=np.array([coeff[d]['direction'] for d in dom])
    gains=np.zeros((3,3))
    for d in dom:
        x=features(d,'train')
        for k,ix in extra.items():
            w=np.zeros(11)
            w[ix]=fit(x[:,:,ix])
            coeff[d][k]=w.tolist()
    for fold in range(4):
        rules=[];probes=[]
        for d in dom:
            x=features(d,'train')[:,:,cols].astype('f')
            mask=np.arange(len(x))%4==fold
            rules.append(fit(x[~mask]))
            probes.append(x[mask])
        for i,x in enumerate(probes):
            def ce(w):
                z=x@w
                return np.mean(logsumexp(z,axis=1)-z[:,0])
            for j in range(3):
                gains[i,j]+=(ce(rules[i])-ce((rules[i]+rules[j])/2))/4
    for i,d in enumerate(dom):
        coeff[d]['avg']=np.average(local,axis=0,weights=sizes).tolist()
        a=(gains[i]>0)*sizes/sizes.sum()
        a[i]=1-a.sum()
        coeff[d]['benefit']=(a@local).tolist()
    (out/'order_weights.json').write_text(json.dumps(dict(rules=coeff,gain=gains.tolist())))
    return coeff
def eval_parts():
    coeff=fit_extra()
    keys=['popular','trend','unordered','last','arrows','direction','dated','clock','avg','benefit']
    report={}
    grid=[0,.25,.5,1,2,4]
    for k in keys:
        group=report[k]={}
        for s in seeds:group[str(s)]={}
        for part in ['valid','test']:
            r={s:[] for s in seeds}
            for d in dom:
                panel=project(features(d,part),np.array(coeff[d][k]))
                if part=='test':
                    # Use a fixed item-ID tie breaker for standalone predictions.
                    cand=queries(d,None,part)[2]
                    tie=np.random.default_rng(425).permutation(int((root/d/'num_items.txt').read_text()))[cand]
                    rr=1+((panel>panel[:,:1])|((panel==panel[:,:1])&(tie>tie[:,:1]))).sum(1)
                    group.setdefault('alone',[]).append(metrics(rr).tolist())
                for seed in seeds:
                    z=np.load(base/('stream'+str(seed))/(part+'.npz'))[d]
                    if part=='valid':
                        r[seed].append([metrics(rank(z+a*panel))[0] for a in grid])
                    else:
                        a=group[str(seed)]['a']
                        r[seed].append(rank(z+a*panel))
            for seed in seeds:
                if part=='valid':
                    v=np.mean(r[seed],0)
                    group[str(seed)].update(a=grid[v.argmax()],val=v.max(),curve=v.tolist())
                else:
                    group[str(seed)]['test']=[metrics(y).tolist() for y in r[seed]]
                    np.savez(out/('audit'+str(seed)+k+'.npz'),**dict(zip(dom,r[seed])))
        print(k,round(np.mean([group[str(s)]['val'] for s in seeds]),4),np.mean([group[str(s)]['test'] for s in seeds],(0,1)).round(4),'alone',np.mean(group['alone'],0).round(4),flush=True)
    (out/'ablation.json').write_text(json.dumps(report))
if __name__=='__main__':eval_parts()
