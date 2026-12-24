"""Fit statistical heads and build label-free residual user messages by cutoff."""
from wide_panels import *
def make_context(j):
    size=len((root/'uids').read_bytes().splitlines())
    states={}
    for d in names:
        p=cache/f'{d}{j}';v=np.load(p/'style.npz');uid=np.load(p/'queries.npz')['uid']
        z=np.zeros((size,6),'f');z[uid]=v['style']
        length=np.zeros(size,'i');length[uid]=v['length']
        states[d]=(z,length)
    for d in names:
        p=cache/f'{d}{j}';q=np.load(p/'queries.npz');u=q['uid'][q['ix']]
        L,l=states[d]
        a=np.column_stack((np.ones(size,'f'),L))
        num=np.zeros(size,'f');real=np.zeros_like(L);wrong=real.copy()
        for src in names:
            if src==d:continue
            E,lenS=states[src]
            ok=(l>0)&(lenS>0)
            proj=np.linalg.solve(a[ok].T@a[ok]+np.eye(7)*16,a[ok].T@E[ok])
            swap=E.copy()
            for t in range(1,33):
                ix=np.where((lenS==t)&ok)[0];swap[ix]=E[np.roll(ix,1)]
            real[ok]+=(E[ok]-a[ok]@proj).clip(-3,3)
            wrong[ok]+=(swap[ok]-a[ok]@proj).clip(-3,3)
            num+=ok
        np.savez(p/'context.npz',local=L[u],extra=real[u]/num[u,None].clip(min=1),shuffled=wrong[u]/num[u,None].clip(min=1),sources=num[u])
def fit(d):
    p=cache/f'{d}2'
    z=np.load(p/'rank.npy',mmap_mode='r')
    ans={}
    for k,cols in [('bag',[0,1,3]),('direction',list(range(5))),('sym',[0,1,3,5,6]),('time',list(range(9)))]:
        def objective(w):
            g=np.zeros(len(cols));loss=0.
            v=np.zeros(9,'f');v[cols]=w
            for i in range(0,len(z),1024):
                q=np.array(z[i:i+1024],'f')
                y=np.einsum('bni,i->bn',q,v)
                l=logsumexp(y,1)
                loss+=(l-y[:,0]).sum(dtype='d')
                e=np.exp(y-l[:,None]);e[:,0]-=1
                g+=np.einsum('bn,bni->i',e,q)[cols]
            return loss/len(z)+.001*w@w,g/len(z)+.002*w
        w=minimize(objective,np.zeros(len(cols)),method='L-BFGS-B',jac=True,options=dict(maxiter=60))
        v=np.zeros(9);v[cols]=w.x
        ans[k]=v.tolist()
    print(d,np.round(ans['time'],3),flush=True)
    return ans
if __name__=='__main__':
    for j in range(1,5):make_context(j)
    config={d:fit(d) for d in names}
    (export/'wide_init.json').write_text(json.dumps(config,indent=1))
