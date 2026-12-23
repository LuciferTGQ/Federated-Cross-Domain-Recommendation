"""Protect the local winner unless both source clients support its replacement."""
from refresh_transfer import *
def test(d,part,pars):
    start=time.time()
    t=16436 if corp=='douban' and part=='test' else end
    if t!=end:ev[d]=rolling(d)
    hist=ev[d]
    h,g,f=incidence(d,hist);freq=h.sum(0).A1
    H=matrix(d,t)[0]
    ch=context(d,t,H)
    us,q,last,c,z=panel(d,part)
    w=weights(d);ac=scales('direction')
    coef=np.array(pars['catalog'],'f')
    obs={}
    ids=np.array(list(hist))
    maps=[]
    for j,s in enumerate([s for s in dom if s!=d]):
        seq=rolling(s) if t!=end else train[s]
        lengths=np.array([len(seq.get(u,[])) for u in ids])
        labels=[us]
        for k in range(5 if part=='test' else 0):
            rng=np.random.default_rng(551+k*100+j)
            mapped=np.arange(len(idmap))
            for l in range(1,17):
                group=ids[lengths==l]
                mapped[group]=rng.permutation(group)
            labels.append(mapped[us])
        maps.append(labels)
    for i in range(0,len(us),128):
        sl=slice(i,i+128)
        y=batch_scores(q,last,z,sl,g,f,freq,w)
        top=y.argmax(2)
        users=np.arange(len(us[sl]))[None,:]
        rep=np.arange(len(seeds))[:,None]
        own=H[us[sl]].toarray()*8/np.sqrt(freq+4)
        for k in range(len(maps[0])):
            x=[]
            for j,(v,p) in enumerate(ch):
                b=v[maps[j][k][sl]]
                x.append((8*(b@p)).astype('f2').astype('f')-own*(b*v[us[sl]]).sum(1)[:,None])
            val=y+ac*(coef[0]*x[0]+coef[1]*x[1])
            lead=val.argmax(2)
            allow=(lead!=top)
            for v in x:allow &= v[users,lead]>v[users,top]
            # Return the original winner to first place. Do not reorder the other candidates.
            base_ranks=ranks(val,c[sl])
            # Sampled ranking must restrict the *same* modified catalog. Previously higher
            # items move down by one if present, previously lower items retain their order.
            def protect(which):
                saved=val[rep,users,top].copy()
                val[rep,users,top]=np.where(which,np.inf,saved)
                rr=ranks(val,c[sl])
                val[rep,users,top]=saved
                return rr
            suffix='' if k==0 else 'Swap'+str(k-1)
            obs.setdefault('agree'+suffix,[]).append(protect(~allow))
            obs.setdefault('plain'+suffix,[]).append(base_ranks)
            if k==0:
                obs.setdefault('hold',[]).append(protect(np.ones_like(top,dtype=bool)))
                obs.setdefault('changed',[]).append(lead!=top)
                obs.setdefault('approved',[]).append(allow)
    final={k:np.concatenate(v,-1) for k,v in obs.items()}
    np.savez(work/f'{d}_{part}_agree.npz',**final)
    print(d,part,round(time.time()-start,2),{k:np.round((100/final[k]).mean((1,2)),4).tolist() for k in ['plain','hold','agree']},flush=True)
if __name__=='__main__':
    params=json.loads((dest/(corp+'_fit.json')).read_text())
    for part in ['valid','test']:
        for d in dom:test(d,part,params[d]);gc.collect()
