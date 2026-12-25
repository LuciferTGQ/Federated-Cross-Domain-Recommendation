"""Attribution diagnostic only. Reassign delivered votes among comparable active recipients.
Keep fitted gates and local scores unchanged. Does the recipient-specific message matter?
No solving or selection on outcomes. Only macro aggregates leave this script.
"""
from cover_risk import *
import scipy.sparse as sp
from shift_drift import source
import csv
B=99
def sparse(path,active):
    with np.load(path) as z:
        W=sp.csr_matrix((z['values'],z['index'],z['offset']),shape=(len(active),len(z['pi'])))
        # Short column blocks avoid searching each long sparse row once per candidate.
        block=64
        width=(W.shape[1]+block-1)//block
        row=np.repeat(np.arange(W.shape[0],dtype='i'),np.diff(W.indptr))*width+W.indices//block
        W=sp.csr_matrix((W.data,(row,W.indices%block)),shape=(W.shape[0]*width,block))
        return W,z['confidence'],z['pi'],width,block
def votes(m,u,c):
    W,mass,prior,width,block=m
    z=mass[u,None]*prior[c]
    row=u[:,None]*width+c//block
    v=np.asarray(W[row.ravel(),c.ravel()%block]).reshape(c.shape)
    return v-np.log1p(z/(.001+z))
def study(tag,d,j,rng):
    folder=pool/tag/(d+str(j));name=d+str(j)
    dest=folder/'aligned_placebo.npz'
    if dest.exists():return np.load(dest)['value']
    # All queries participate in the reallocation, including users with no held-out hit.
    panels=[];gates=[]
    for s in seeds:
        v=panel(tag,d,s,j)
        cfg=json.loads((pool/tag/(d+str(s)+'_risks.json')).read_text())
        gates.append([apply(v,cfg[k])[1] for k in ['long','joint']])
        panels.append(v)
    n=len(v.uid);q=np.load(source/tag/name/'q.npz')
    src=[];bins=[]
    for k in range(2):
        active=v.active[:,k]>0
        a=sparse(source/'rich'/tag/name/(str(k)+'_real.npz'),active)
        b=sparse(source.parent/'stability'/tag/'recent'/name/('real'+str(k)+'.npz'),active)
        src.append((a,b))
        length=(q['x']<len(a[2])).sum(1)
        assert length.min()>0
        # Condition on local prefix length and the presence of long/short support.
        group=np.floor(np.log2(length)).astype(int)*4+2*(a[1]>0)+(b[1]>0)
        bins.append([np.flatnonzero(active&(group==g)) for g in np.unique(group[active])])
    # Positives outside every fixed top-128 cannot move. Skip only the arithmetic for those rows.
    take=np.flatnonzero(np.logical_or.reduce([v.label>=0 for v in panels])&v.active.any(1))
    c=np.hstack([v.col[take] for v in panels])
    # Query-level logit, gate and item arrays remain local. First run preserves every original match.
    obs=[];switched=[]
    for r in range(B+1):
        long=[];short=[];count=0
        for k,(a,b) in enumerate(src):
            u=np.arange(n)
            if r:
                for ix in bins[k]:u[ix]=rng.permutation(ix)
            count+=int((u!=np.arange(n)).sum())
            long.append(votes(a,u[take],c))
            short.append(votes(b,u[take],c))
        switched.append(count)
        L=np.stack(long,axis=2);R=np.stack(short,axis=2)
        C=np.where(L*R>0,np.sign(L)*np.minimum(abs(L),abs(R)),0.)
        scores=[]
        for m,p in enumerate(panels):
            sl=slice(128*m,128*(m+1));out=[]
            for h,voteset in enumerate((L,C)):
                # Restrict the calculation to eligible rows. Leave all other ranks unchanged.
                u=p.label[take]>=0;ix=take[u]
                z=p.scores[ix]+np.einsum('ns,nks->nk',gates[m][h][ix],voteset[u,sl,:])
                ii=p.col[ix];l=p.label[ix,None]
                t=np.take_along_axis(z,l,1)
                rank=1+((z>t)|((z==t)&(ii<np.take_along_axis(ii,l,1)))).sum(1)
                if r==0:
                    before=np.load(pool/tag/(d+str(seeds[m])+'_risks.npz'))[str(j)+'/'+('long','joint')[h]]
                    assert np.array_equal(rank,before[1,ix]),(tag,d,j,m,h)
                out.append((metrics(rank)-metrics(p.local[1,ix])).sum(0)/n)
            scores.append(out)
        obs.append(np.mean(scores,0))
    np.savez(dest,value=obs,changed=switched)
    print(tag,d,j,len(take),int(np.mean(switched[1:])),flush=True)
    return np.array(obs)
def main():
    rows=[]
    for i,tag in enumerate(['expanded','douban']):
        for j in [4,5]:
            results={}
            for k,d in enumerate(domains(tag)):
                results[d]=study(tag,d,j,np.random.default_rng(49220+100*i+10*j+k))
            results['macro']=np.mean(list(results.values()),0)
            for d,z in results.items():
                for h,key in enumerate(['long','joint']):
                    for k,metric in enumerate(['MRR','HR10','NDCG10']):
                        orig=z[0,h,k];null=z[1:,h,k]
                        rows.append([tag,j,d,key,metric,orig,null.mean(),*np.percentile(null,[2.5,97.5]),int(sum(null>=orig)),len(null)])
    with (pool.parent/'aligned_placebo.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f);w.writerow('data period domain arm metric real shuffled_mean q025 q975 at_least_real draws'.split())
        w.writerows(rows)
if __name__=='__main__':main()
