"""Pure fitted graph scores with no neural components on the identical panels."""
from flow_data import *
for d in dom:
    params=json.loads((export/'rhythm.json').read_text())[d]
    w=np.array(params['forward'],'f')
    clock=np.array(json.loads((export/'calendar.json').read_text())[d],'f')
    for j in [3,4]:
        p=flow/f'{d}{j}'
        a=np.load(p/'readout.npy',mmap_mode='r')
        c=np.load(p/'time.npy',mmap_mode='r')
        panel=np.load(p/'panel.npz')
        style=np.load(p/'rhythm.npz')
        x=panel['x'];candidate=panel['c']
        own=style['local']@np.array(params['local'],'f')
        ext=style['extra']@np.array(params['extra'],'f')
        swap=style['shuffled']@np.array(params['extra'],'f')
        n=a.shape[1]
        scores={}
        base5=weights(d)[[0,2,3,4,5]]
        for start in range(0,len(a),96):
            sl=slice(start,start+96)
            g=np.concatenate([a[sl],c[sl]],-1).astype('f')
            for k,theta in [('direction',np.r_[base5,np.zeros(4,'f')]),('clock',clock),('undirected',np.array(params['symmetric'],'f')),('ordered',w),('local',w+own[sl]),('cross',w+own[sl]+ext[sl]),('shuffled',w+own[sl]+swap[sl])]:
                if theta.ndim==1:theta=np.broadcast_to(theta,(len(g),len(theta)))
                z=np.einsum('bi,bki->bk',theta,g)
                i,t=np.where(x[sl]<n);z[i,x[sl][i,t]]=-np.inf
                cand=candidate[sl];tgt=cand[:,0]
                # Ties resolve by catalog identifier, independent of positive placement.
                y=z[np.arange(len(z)),tgt,None]
                sm=np.take_along_axis(z,cand,1)
                r1=1+((sm>y)|((sm==y)&(cand<tgt[:,None]))).sum(1)
                r2=1+((z>y)|((z==y)&(np.arange(n)<tgt[:,None]))).sum(1)
                scores.setdefault(k,[]).append(np.stack((r1,r2)))
        scores={k:np.concatenate(r,1) for k,r in scores.items()}
        np.savez(flow/d/('stats'+str(j)+'.npz'),**scores)
        print(d,j,{k:round(float((100/r[1]).mean()),4) for k,r in scores.items()},flush=True)
