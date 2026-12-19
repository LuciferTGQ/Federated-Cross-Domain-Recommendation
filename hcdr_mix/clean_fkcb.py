"""Sensitivity check only. Original validation choices, training, and models stay frozen."""
from masked import (Path,np,torch,json,os,tensor,read_train,freeze,inputs,metric,
                    kernel,local_k,make_features,select)
from bridge import local
from hashlib import sha256
from aggregate import seeds,rnd

domains=['Food','Kitchen','Clothing','Beauty']
root=Path('private/hcdr-v2-fkcb').resolve()

def panel(d,j):
    path=Path('data')/(d+'_FKCB')
    u,it=inputs('FKCB',d,'test')
    known=[set() for _ in range(len(u))]
    for split in ['train','valid','test']:
        for a,b in np.loadtxt(path/(split+'_data.txt'),dtype=int):
            known[a].add(b)
    n=int((path/'num_items.txt').read_text())
    rng=np.random.default_rng(42+j)
    clean=it.cpu().numpy()
    replaced=0
    for a,row in zip(u.tolist(),clean):
        seen=known[a].copy()
        missing=[]
        for col,b in enumerate(row[1:],1):
            if b in seen:missing.append(col)
            seen.add(b)
        # Keep every distinct eligible original negative. Redraw only missing slots.
        replaced+=len(missing)
        for col in missing:
            b=int(rng.integers(n))
            while b in seen:b=int(rng.integers(n))
            row[col]=b
            seen.add(b)
        assert len(set(row))==1000 and known[a].isdisjoint(row[1:])
    digest=sha256(clean.astype('<i8').tobytes()).hexdigest()
    return (u,tensor(clean)),dict(replaced=replaced,sha256=digest)

@torch.no_grad()
def evaluate(seed,queries):
    w=json.loads((root/f'masked-D-{seed}-{seed}'/'fit.json').read_text())
    banks=[[],[]]
    refs=[]
    for j,d in enumerate(domains):
        x,*_=read_train('FKCB',d)
        low,rating=freeze('FKCB',d,j,x,root,f'D-{seed}')
        banks[0].append(kernel(local_k(x)))
        banks[1].append(kernel(low))
        u,it=queries[j]
        refs.append(local(x)[u[:,None],it]+rating[u[:,None],it])
        del rating,x
    results={}
    for j,d in enumerate(domains):
        x,*_=read_train('FKCB',d)
        ks=[k for bank in banks for l,k in enumerate(bank) if l!=j]
        f=make_features(x,queries[j],ks)
        adj=f[:,:,:3]@tensor(w[d]['local'])
        ref=refs[j]
        results.setdefault('D',[]).append(metric(ref))
        for k in ['domain','personal','equal','graph','local_adjust']:
            if k=='local_adjust':
                r=f[:,:,:3]@tensor(w[d]['domain'][:3])
            else:r=select(f,k,len(domains)-1)@tensor(w[d][k])
            results.setdefault(k,[]).append(metric(ref+(r-adj)))
        del f
    for k in list(results):
        if k=='D':continue
        v=root/f'residual-{seed}'
        gate=np.load(v/f'valid-{k}.npy')[:,:,0].mean(1)>np.load(v/'valid-reference.npy')[:,:,0].mean(1)
        results['gate_'+k]=np.where(gate[:,None,None],results[k],results['D'])
    return {k:np.stack(v) for k,v in results.items()}

if __name__=='__main__':
    cwd=Path.cwd()
    os.chdir(root/'src')
    q,info=zip(*(panel(d,j) for j,d in enumerate(domains)))
    runs=[evaluate(seed,q) for seed in seeds]
    os.chdir(cwd)
    dest=root/'clean'
    dest.mkdir(exist_ok=True)
    report=dict(domains=domains,seeds=seeds,metrics=['MRR','HR@10','NDCG@10'],units='percent',panels=info,scores={})
    for k in runs[0]:
        a=np.stack([r[k] for r in runs])
        np.save(dest/(k+'.npy'),a)
        report['scores'][k]=dict(mean=rnd(a.mean((0,1,2))),seeds=rnd(a.mean((1,2))),domains=rnd(a.mean((0,2))))
        print(k,np.round(a.mean((0,1,2)),3))
    Path('hcdr_mix/clean.json').write_text(json.dumps(report,indent=2),encoding='utf8')
