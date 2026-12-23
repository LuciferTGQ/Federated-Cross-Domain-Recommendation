"""Fixed weights and item prototypes. Permute linked query accounts within source length."""
from sparse_fit import *
from sparse_summary import metrics,CI
@torch.no_grad()
def measure(cfg,refresh=False):
    b=load_target('Movie',cfg)
    u,c,mask=b.ev['test']
    if refresh:
        seq=[r[1:-1][-int(cfg[1:]):] for r in records('Movie','test')]
        b.x[u]=pad_sequence([torch.tensor(q) for q in seq],batch_first=True,padding_value=b.n).cuda()
    x=b.x[u]; pos=(x<b.n).sum(1)-1
    row=torch.arange(len(u),device='cuda')
    for method in ['bridge','bridgeBag']:
        if refresh and method!='bridge':continue
        if not (b.path/(method+'42')/'done.json').exists():continue
        result=[]
        for seed in [42,2026,2027]:
            path=b.path/(method+str(seed))
            model=Target(b,method).cuda().eval()
            model.load_state_dict(torch.load(path/'best.pt',map_location='cpu',weights_only=True))
            z=model.predict(x,u,model.encode(b.frames[3]))
            base,_=model.score(z,x,u,row,pos,3,None)
            access=model.access(z[row,pos]).sigmoid()
            parts=[]
            for s,(vec,_,proto) in zip(b.meta['sources'],source_inputs(b,seed,refresh=refresh)[3]):
                name=f'{s}{seed}'+('_2014.pt' if refresh else '.pt')
                saved=torch.load(store/'source'/name,weights_only=True,map_location='cpu')
                ids,count,_=saved if refresh else saved[-1]
                length=torch.zeros(len(pp.idmap),device='cuda',dtype=torch.long)
                length[ids.cuda()]=count.cuda()
                length=length[b.gids]
                mean=torch.zeros_like(vec)
                groups=[]
                for l in range(1,17):
                    ix=torch.where(length==l)[0]
                    if len(ix):
                        mean[ix]=vec[ix].mean(0)
                        groups.append(ix)
                parts.append((vec,proto,groups,mean))
            rng=torch.Generator(device='cuda').manual_seed(8801)
            ranks=[]
            for r in range(103):
                # 0 actual, 1 pooled mean, 2 individual deviation only, 3 cut, 4..102 random.
                add=0.
                for k,(vec,proto,groups,mean) in enumerate(parts):
                    if r==3:break
                    if r>=4:
                        perm=torch.arange(len(vec),device='cuda')
                        for ix in groups:
                            perm[ix]=ix[torch.randperm(len(ix),device='cuda',generator=rng)]
                        v=vec[perm[u]]
                    elif r==1:v=mean[u]
                    elif r==2:v=vec[u]-mean[u]
                    else:v=vec[u]
                    add=add+access[:,k:k+1]*((v@proto.T)*.125)
                marks=(base+add).gather(1,c)
                ranks.append(1+(marks[:,1:]>marks[:,:1]).sum(1))
            ranks=torch.stack(ranks)[:,mask].cpu().numpy()
            with np.load(path/('testfresh.npz' if refresh else 'testown.npz')) as q:assert np.array_equal(q['sample'][mask.cpu().numpy()],ranks[0])
            np.save(path/('identity_fresh.npy' if refresh else 'identity.npy'),ranks)
            result.append(100/ranks)
        a=np.mean(result,0)
        values=a.mean(1)
        delta=a[0]-a[4:].mean(0)
        res=dict(real=values[0],mean=values[1],residual=values[2],cut=values[3],
                 random=values[4:].mean(),delta=delta.mean(),paired95=CI(delta),
                 random_ge_real=int(sum(values[4:]>=values[0])),permutations=99,
                 seedDelta=[float((q[0]-q[4:].mean(0)).mean()) for q in result],draws=values[4:].tolist())
        print(cfg,method,np.round([*values[:4],res['random'],res['delta'],*res['paired95']],3),res['random_ge_real'],flush=True)
        yield method,res
if __name__=='__main__':
    if 'confirm' in sys.argv:
        report={cfg:dict(measure(cfg)) for cfg in ('r2','r8')}
        for cfg in ('k2','k4','k8','k16'):report[cfg+'_fresh']=dict(measure(cfg,True))
        Path('temporal_graph/sparse_results/identity_sensitivity.json').write_text(json.dumps(report,indent=1))
        sys.exit(0)
    report={cfg:dict(measure(cfg)) for cfg in ('k2','k4','k8','k16')}
    Path('temporal_graph/sparse_results/identity.json').write_text(json.dumps(report,indent=1))
