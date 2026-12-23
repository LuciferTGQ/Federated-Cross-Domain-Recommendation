"""Does the order in the *source* domain matter? Fixed-checkpoint, fixed-weight counterfactual."""
from pathlib import Path
from graph import *
from combine import norm
uid,ds=data_all()
H=[incidence(g,END) for g in ds]
def kernel(d,h,mode):
    rows=records(d,'train')
    # Retain original hyperedge weights and binary degrees. Reweight only matching events.
    deg=h.sum(0).A1
    scale=(1-deg/h.nnz)/np.maximum(deg,1)
    weights=[]
    for r in rows:
        k=len(r)-1
        pos=np.arange(k,dtype=float)
        age=pos[::-1] if mode=='recent' else pos
        a=2.**(-age/4) if mode!='uniform' else np.ones_like(age)
        weights.extend(a/a.mean()/np.sqrt(k))
    mat=sp.csr_matrix((np.array(weights,'f'),([uid[r[0]] for r in rows for _ in r[1:]],[i for r in rows for i in r[1:]])),shape=h.shape)
    return (mat@sp.diags(scale)@mat.T).tocsr()
results={}
for mode in ['uniform','recent','early']:
    A=[kernel(d,h,mode) for d,h in zip(dom,H)]
    panel={}
    for i,d in enumerate(dom):
        h=H[i];a=sum(t for j,t in enumerate(A) if j!=i).tocsr()
        a.setdiag(0);a.eliminate_zeros()
        a=sp.diags(1/np.maximum(a.sum(1).A1,1e-6))@a
        for part in ('valid','test'):
            u,_,c=evaluation(uid,d,part,h.shape[1])
            ext=np.log1p(100*take(a[u]@h,c))
            with np.load(out/(d+part+'.npz')) as p:
                if mode=='uniform':np.testing.assert_allclose(ext,p['cross'],atol=1e-5)
                panel[d,part]=norm(p['graph']),norm(ext),p['overlap']
    results[mode]={}
    for seed in (42,2026,2027):
        path=out/('direct'+str(seed))
        if not (path/'combo.json').exists():continue
        cfg=json.loads((path/'combo.json').read_text())
        info={'cross_weight':cfg['cross_coeff']}
        for part in ('valid','test'):
            all_users=[];shared=[]
            with np.load(path/(part+'.npz')) as logits:
                for d in dom:
                    g,z,o=panel[d,part]
                    score=norm(logits[d])+cfg['local_coeff']*g+cfg['cross_coeff']*z
                    all_users.append(stats(score));shared.append(stats(score[o]))
            info[part]=np.mean(all_users,0).tolist()
            info[part+'_shared']=np.mean(shared,0).tolist()
            info[part+'_domains']=np.stack(all_users).tolist()
        results[mode][seed]=info
    print(mode,*[(k,round(np.mean([r[k][0] for r in results[mode].values()]),4)) for k in ('valid','test','test_shared')],flush=True)
name=out.name if amazon else 'shop' if shop else 'douban'
Path('temporal_graph',name+'_transfer.json').write_text(json.dumps(results,indent=1))
