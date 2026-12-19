"""Strong reference check. Reuse previously fitted predictors; do not learn from test targets."""
from masked import *
from bridge import local
@torch.no_grad()
def evaluate(scene,seed,split):
    root=Path('private/hcdr-v2'+('-fkcb' if scene=='FKCB' else '')).resolve()
    tag=f'D-{seed}'
    source=root/f'masked-{tag}-{seed}'
    weights=json.loads((source/'fit.json').read_text())
    dest=root/f'residual-{seed}'
    dest.mkdir(exist_ok=True)
    cwd=Path.cwd()
    os.chdir(root/'src')
    dom=['Book','Movie','Music'] if scene=='BMM' else ['Food','Kitchen','Clothing','Beauty']
    banks=[[],[]]
    pair_scores=[]
    for j,d in enumerate(dom):
        x,*_=read_train(scene,d)
        banks[0].append(kernel(local_k(x)))
        low,rating=freeze(scene,d,j,x,root,tag)
        banks[1].append(kernel(low))
        u,it=inputs(scene,d,split)
        pair_scores.append(rating[u[:,None],it])
        del x,rating
    diagnostic="--diagnose" in sys.argv
    if split=="valid" and not diagnostic:
        v=np.load(root/'control/valid-D.npy')[:,:,0].mean()
        log=(root/f'D-original-{seed}'/'console.log').read_text(encoding='utf8',errors='replace')
        import re
        net=100*float(re.findall(r'Selected round \d+, validation MRR ([.\d]+)',log)[-1])
        (dest/'ref.json').write_text(json.dumps(dict(kernel=v,model=net,neural=int(net>v))))
    add=json.loads((dest/'ref.json').read_text())['neural']
    output={}
    for j,d in enumerate(dom):
        x,*_=read_train(scene,d)
        u,it=inputs(scene,d,split)
        ref=local(x)[u[:,None],it]+add*pair_scores[j]
        if not diagnostic:output.setdefault('reference',[]).append(metric(ref))
        for null in [False,True]:
            ks=[]
            for bank in banks:
                for l,k in enumerate(bank):
                    if l==j:continue
                    if null:
                        p=tensor(np.random.default_rng(seed+l*251).permutation(len(x)))
                        k=k[p][:,p]
                    ks.append(k)
            f=make_features(x,(u,it),ks)
            main=f[:,:,:3]@tensor(weights[d]['local'])
            if diagnostic:
                # Same fitted domain model; ablate only at inference, without refitting.
                w=tensor(weights[d]['domain'])
                z=select(f,'domain',len(dom)-1)
                adj=z[:,:,:3]@w[:3]-main
                if null:
                    output.setdefault('fixed_shuffle',[]).append(metric(ref+adj+z[:,:,3:]@w[3:]))
                else:
                    output.setdefault('local_adjust',[]).append(metric(ref+adj))
                del f,z
                continue
            modes=['shuffled'] if null else ['domain','personal','equal','graph','encoder']
            for mode in modes:
                z=select(f,mode,len(dom)-1)
                w=tensor(weights[d][mode])
                residual=z@w-main
                output.setdefault(mode,[]).append(metric(ref+residual))
                if mode in ('domain','personal'):
                    output.setdefault(mode+'_sources_only',[]).append(metric(ref+z[:,:,3:]@w[3:]))
            del f,z
    os.chdir(cwd)
    for mode,y in output.items():
        a=np.stack(y)
        np.save(dest/f'{split}-{mode}.npy',a)
        print(scene,seed,split,mode,np.round(a.mean((0,1)),3),flush=True)
if __name__=='__main__':
    for scene in ['BMM','FKCB']:
        for seed in [42,2026,2027]:
            evaluate(scene,seed,sys.argv[1])
