"""Frozen-encoder mechanism tests. Preserve recency slots; random slots control the constraint."""
from cover_risk import *
from relation_report import estimate
import scipy.sparse as sp
import csv
dst=Path('private/renew/balance')
def place(v,delta,groups=None):
    # Assign the kth item in each group to its kth original slot.
    if groups is None:
        order=np.lexsort((v.col,-(v.scores+delta)),axis=1)
    else:
        prior=np.lexsort((v.col,-v.scores),axis=1)
        g=np.take_along_axis(groups,prior,1)
        slots=np.argsort(g,axis=1,kind='stable')
        ranked=np.lexsort((v.col,-(v.scores+delta),groups),axis=1)
        order=np.empty_like(prior)
        np.put_along_axis(order,slots,ranked,axis=1)
    ok=v.label>=0
    rr=v.local.copy()
    a=np.argmax(order[ok]==v.label[ok,None],1)
    rr[1,ok]=a+1
    if v.sample is not None:
        neg=np.take_along_axis(v.sample[ok],order[ok],1)
        rr[0,ok]=1+(neg&(np.arange(order.shape[1])<a[:,None])).sum(1)
    return rr
def group(z,n):
    # Uniform occupancy in two bands per list. Ties use deterministic item noise.
    ix=np.lexsort((n,z),axis=1)
    g=np.zeros_like(ix)
    np.put_along_axis(g,ix[:,:ix.shape[1]//2],1,axis=1)
    return g
def balance(v,delta,share,days,swap):
    noise=np.random.default_rng(7727).random(len(share))
    rec=group(share[v.col],noise[v.col])
    rand=group(noise[v.col],v.col)
    # Shrink only the effect on lists with thin recent histories, using the relative
    # support of the recipient compared with the serving cohort. No outcome input.
    a=np.minimum(1.,np.sqrt((days+1)/(np.mean(days)+1)))
    return dict(local=v.local,long=place(v,delta),mismatch=place(v,swap),
        preserve=place(v,delta,rec),random=place(v,delta,rand),
        wrong_preserve=place(v,swap,rec),recent=place(v,delta*a[:,None]),
        combined=place(v,delta*a[:,None],rec))
def frozen(tag,j,d):
    name=d+str(j)
    z=np.load(Path('private/personal')/tag/name/'q.npz')
    H=sp.load_npz(Path('private/stability')/tag/'recent'/(name+'.npz'))
    count=H.getnnz(axis=0)
    year=(H>=.625)
    young=year.sum(0).A1
    share=(young+3*young.sum()/count.sum())/(count+3.)
    days=year.sum(1).A1[z['ids']]
    carry={}
    for s in seeds:
        pars=json.loads((pool/tag/f'{d}{s}_risks.json').read_text())['long']
        v=panel(tag,d,s,j);w=panel(tag,d,s,j,True)
        obs=balance(v,apply(v,pars)[0],share,days,apply(w,pars)[0])
        assert np.array_equal(obs['long'],np.load(pool/tag/f'{d}{s}_risks.npz')[str(j)+'/long'])
        for k,r in obs.items():carry.setdefault(k,[]).append(r)
    np.savez(dst/(tag+'_'+name+'.npz'),uid=v.uid,**carry)
    return v.uid,{k:metrics(np.stack(x)).mean(0) for k,x in carry.items()}
def run():
    dst.mkdir(parents=True,exist_ok=True)
    scores=[];ci=[]
    for tag in ['expanded','douban']:
        for j in [4,5]:
            ds=domains(tag)
            ids,rows=zip(*(frozen(tag,j,d) for d in ds))
            arms={k:[r[k] for r in rows] for k in rows[0]}
            for k,X in arms.items():
                a=[x.mean(1) for x in X];macro=np.mean(a,0)
                for d,z in zip(ds+['macro','micro'],a+[macro,np.concatenate(X,1).mean(1)]):
                    scores.append([tag,j,d,k,*np.round(z.flatten(),7)])
                print(tag,j,k,*macro[1].round(5),flush=True)
            for i,key in enumerate(('MRR','HR','NDCG')):
                pairs={(a,b):([x[:,:,i] for x in arms[a]],[x[:,:,i] for x in arms[b]]) for a,b in
                 [('preserve','random'),('preserve','long'),('preserve','wrong_preserve'),('long','mismatch')]+[(k,'local') for k in arms if k!='local']}
                interval=estimate(pairs,ids,[np.ones(len(u),bool) for u in ids])
                for (a,b),v in interval.items():ci.append([tag,j,key,a,b,*np.round(v[1],7)])
    for name,header,rows in [('scores','data period domain model sMRR sHR sNDCG MRR HR NDCG',scores),
                              ('paired','data period metric arm control diff lo hi',ci)]:
        with (dst/(name+'.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
if __name__=='__main__':run()
