"""Cost-sensitive source selection. Freeze selectors on validation, use identical test candidates."""
from refresh_fit import *
def evaluate(d,part,pars,selection=None):
    start=time.time()
    t=16436 if corp=='douban' and part=='test' else end
    if t!=end:ev[d]=rolling(d)
    hist=ev[d]
    h,g,f=incidence(d,hist)
    freq=h.sum(0).A1
    H=matrix(d,t)[0]
    ch=context(d,t,H)
    us,q,last,c,z=panel(d,part)
    w=weights(d)
    ac=scales('direction')
    obs={}
    # Same-activity swaps, independently in each source, for a negative control.
    ids=np.array(list(hist))
    relabel=[]
    for j,s in enumerate([s for s in dom if s!=d]):
        seq=rolling(s) if t!=end else train[s]
        lengths=np.array([len(seq.get(u,[])) for u in ids])
        mapped=[]
        for k in range(5):
            rng=np.random.default_rng(551+k*100+j)
            labels=np.arange(len(idmap))
            for l in range(1,17):
                group=ids[lengths==l]
                labels[group]=rng.permutation(group)
            mapped.append(labels[us])
        relabel.append(mapped)
    for i in range(0,len(us),96):
        sl=slice(i,i+96)
        y=batch_scores(q,last,z,sl,g,f,freq,w)
        x=signalX(ch,us[sl])
        def record(k,arr):
            obs.setdefault(k,[]).append(ranks(arr,c[sl]))
        def shift(x,coeff):return ac*(x@np.array(coeff,'f'))
        record('local',y)
        record('previous',y+shift(x,pars['profile']))
        # Remove the account itself from profiles even for truncated, formerly seen events.
        own=H[us[sl]].toarray()*8/np.sqrt(freq+4)
        for j,(v,a) in enumerate(ch):
            x[:,:,j]-=own*(v[us[sl]]**2).sum(1)[:,None]
        record('catalog',y+shift(x,pars['catalog']))
        top=np.argpartition(-y,99,axis=2)[:,:,:100]
        vals=np.take_along_axis(y,top,2)
        # Only reorder the local shortlist; write the old ordered scores back to new positions.
        def rerank(k,delta):
            scores=vals+np.take_along_axis(delta,top,2)
            where=np.take_along_axis(top,np.argsort(scores,axis=2),axis=2)
            tmp=y.copy()
            np.put_along_axis(tmp,where,np.sort(vals,axis=2),axis=2)
            record(k,tmp)
        rerank('short',shift(x,pars['head']))
        for j in [0,1]:
            record('only'+str(j),y+ac*(pars['catalog'][j]*x[:,:,j]))
        if part=='test':
            for method,coef in selection.items():
                record(method,y+shift(x,coef))
            for k in range(5):
                a=[]
                for j,(v,p) in enumerate(ch):
                    b=v[relabel[j][k][sl]]
                    a.append((8*(b@p)).astype('f2').astype('f')-own*(b*v[us[sl]]).sum(1)[:,None])
                wrong=np.stack(a,-1)
                for method,coef in selection.items():record(method+'Swap'+str(k),y+shift(wrong,coef))
    obs={name:np.concatenate(v,2) for name,v in obs.items()}
    np.savez(work/f'{d}_{part}_transfer.npz',u=us,**obs)
    print(d,part,round(time.time()-start,1),{k:np.round((100/v).mean((1,2)),4).tolist() for k,v in obs.items() if 'Swap' not in k},flush=True)
    return obs
def decide():
    settings={}
    for d in dom:
        obs=evaluate(d,'valid',params[d])
        delta=[(metrics(obs['only'+str(j)][1])-metrics(obs['local'][1])).mean(1) for j in [0,1]]
        # Retain a source only if full MRR and NDCG both improve, with MRR up on >=2 seeds.
        ok=[(v[:,0]>0).sum()>=2 and v[:,0].mean()>0 and v[:,2].mean()>0 for v in delta]
        coef=np.array(params[d]['catalog'])
        settings[d]=dict(source=[s for s in dom if s!=d],gain=np.array(delta).tolist(),coefficients={'screen':(coef*ok).tolist(),'half':(.5*coef).tolist()})
    return settings
if __name__=='__main__':
    params=json.loads((dest/(corp+'_fit.json')).read_text())
    f=dest/(corp+'_decisions.json')
    if sys.argv[1]=='valid':f.write_text(json.dumps(decide(),indent=1))
    else:
        selections=json.loads(f.read_text())
        for d in dom:evaluate(d,'test',params[d],selections[d]['coefficients']);gc.collect()
