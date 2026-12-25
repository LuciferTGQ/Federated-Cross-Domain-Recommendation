"""Separate population change and within-returner change in macro transfer gain.
Account clustering preserves domain overlap, repeated dates and paired seeds.
This post-hoc cohort uses future return information and is never a policy input.
"""
import numpy as np
from sparse_summary import metrics
import bridge_edges as ed
from bridge_report import load
from credit_model import write
out=ed.root/'drift'
arms=['real','sparse_real','trust_long','trust_prefix','choice_real','choice_fixed','choice_joint','user_vs_shuffled','user_vs_fixed']
def run(t,tab):
    grid=[];users=[]
    for d in ed.domains[t]:
        parts=[]
        for j in (5,6):
            arr=[]
            with np.load(ed.root/'assignment'/t/d/f'{j}.npz') as f:
                avg_null=metrics(f['ranks'][:,:,1:]).mean(2)
                order=f['uid']
            for si,s in enumerate(ed.seeds):
                uid,_,_,_,r=load(t,d,s,j,['trust','sparse','choice'])
                assert np.array_equal(uid,order)
                arr.append(np.stack([r[k]-r['local'] for k in arms[:-2]]+
                            [r['choice_real']-avg_null[si],r['choice_real']-r['choice_fixed']],1))
            parts.append((uid,np.mean(arr,0)))
        (a,x),(b,y)=parts
        uid,ix,iy=np.intersect1d(a,b,return_indices=True)
        assert len(uid)==len(b)
        users.append(a)
        grid.append((a,x,uid,x[ix],y[iy]))
    all_uid=np.unique(np.concatenate(users));n=len(all_uid)
    # Same weights in all six cells. Chunking bounds CPU RAM.
    rng=np.random.default_rng(591225)
    reps=[]
    for batch in range(20):
        w=rng.multinomial(n,np.full(n,1./n),size=100).astype('f')
        if batch==0:w=np.concatenate([np.ones((1,n),'f'),w])
        combined=[]
        for a,x,b,z,y in grid:
            def avg(ids,M):
                v=w[:,np.searchsorted(all_uid,ids)]
                return ((v@M.reshape(len(ids),-1).astype('f'))/v.sum(1,keepdims=True)).reshape(len(w),len(arms),3)
            combined.append(np.stack([avg(a,x),avg(b,z),avg(b,y)],-1))
        reps.append(np.mean(combined,0))
    a,b,c=np.concatenate(reps).transpose(3,0,1,2)
    blocks={'previous_all':a,'previous_matched':b,'next_matched':c,'composition':b-a,'within':c-b,'overall':c-a}
    for label,X in blocks.items():
        lo,hi=np.percentile(X[1:],[2.5,97.5],axis=0)
        for k,arm in enumerate(arms):
            for m,name in enumerate(['MRR','HR10','NDCG10']):
                tab.append([t,arm,name,label,*np.round([X[0,k,m],lo[k,m],hi[k,m]],7)])
    print(t,'composition, within for MRR',np.stack([b[0,:,0]-a[0,:,0],c[0,:,0]-b[0,:,0]],1).round(4))
if __name__=='__main__':
    out.mkdir(exist_ok=True,parents=True)
    rows=[]
    for t in ed.domains:run(t,rows)
    write(out,'drift','data arm metric component delta low high',rows)
