"""Predefined sensitivity: reweight earlier query items at fixed coefficients, no refitting."""
from graph import *
from combine import norm,rank
def decay():
    uid,gs=data_all()
    for d,g in zip(dom,gs):
        h=incidence(g,END)
        a=operator(h.T.tocsr())
        a.setdiag(0);a.eliminate_zeros()
        # Symmetric item cosine control also evaluated with the same log transform.
        b=h.T@h
        di=sp.diags(1/np.sqrt(b.diagonal()))
        b=(di@b@di).tocsr()
        u,x,c=evaluation(uid,d,'test',g[-1])
        r=records(d,'test')
        vals={}
        for name in ['recent','old','cosine']:
            w=[]
            for seq in r:
                z=np.arange(len(seq)-2)
                v=2**(-(z[::-1] if name=='recent' else z)/4.)
                w.extend(v/v.mean() if name!='cosine' else np.ones(len(z)))
            mat=sp.csr_matrix((np.array(w,'f'),([i for i,v in enumerate(r) for _ in v[1:-1]],[a0 for v in r for a0 in v[1:-1]])),shape=x.shape)
            vals[name]=norm(np.log1p(100*take(mat@(b if name=='cosine' else a),c)))
        np.savez(out/(d+'decay.npz'),**vals)
def effect(kind,seed):
    p=out/(kind+seed)
    cfg=json.loads((p/'combo.json').read_text())
    a,b=cfg['local_coeff'],cfg['cross_coeff']
    def z(key):return np.load(out/key/'test.npz')
    base=z(kind+seed)
    rev=np.load(out/('fed'+seed)/'reverse.npz')
    orig=z('fed'+seed)
    diff={d:rev[d]-orig[d] for d in dom}
    results={}
    for j,d in enumerate(dom):
        prior=np.load(out/(d+'test.npz'))
        extra=np.load(out/(d+'decay.npz'))
        seq=norm(base[d])
        loc=norm(prior['graph'])
        ext=norm(prior['cross'])
        v=seq+a*loc+b*ext
        # For learned filters, direct history input is mean/normalised sum, hence invariant to reversal.
        terms=dict(full=v,reverse=norm(base[d]+diff[d])+a*loc+b*ext,
                   recent=seq+a*extra['recent']+b*ext,
                   old=seq+a*extra['old']+b*ext,
                   cosine=seq+a*extra['cosine']+b*ext,
                   no_prior=seq+b*ext,local_prior=seq+a*loc,
                   shuffled=seq+a*loc+b*norm(prior['shuf']))
        if kind=='dual':
            for alt in ('fed','personal','noedge','isolated'):
                s=norm(z(alt+seed)[d])
                terms['match_'+alt]=s+a*loc+b*ext
                if alt=='isolated':terms['no_comm']=s+a*loc
        for k,s in terms.items():
            results.setdefault(k,[]).append(rank([s])[0])
    np.savez(p/'controls.npz',**{k+str(j):q for k,r in results.items() for j,q in enumerate(r)})
    print(kind,seed,{k:round(np.mean([np.mean(100/q) for q in r]),3) for k,r in results.items()},flush=True)
if __name__=='__main__':
    decay()
    for seed in ['42','2026','2027']:
        for k in ('fed','dual'):effect(k,seed)
