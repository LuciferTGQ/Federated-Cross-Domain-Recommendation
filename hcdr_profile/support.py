"""Explain, without changing scores, which support strata drive the shrinkage gap."""
from prior import *
@torch.no_grad()
def analyze(s,weights):
    ds=scenes[s]
    xs={d:train_matrix(data(s,d)) for d in ds}
    vs={d:source_view(x) for d,x in xs.items()}
    result={}
    vals=np.load(root/s/'test'/'paired.npz')
    freq=[]
    pred=[]
    for d,x in xs.items():
        c=tensor(np.array(get(panel(s,d,'test'),'ids'),dtype=np.int64))
        u=torch.arange(len(c),device='cuda')
        a=tensor(x.toarray())
        n=a.sum(0)[c]
        freq.append(n[:,0].cpu().numpy())
        obs=a[u[:,None],c]
        den=(n-obs).clamp_min(1)
        b,l,*w=weights[d]['mean_dist']
        offset=0.
        for j,g in enumerate(srcs(s,d)):
            v=tensor(whiten(vs[g]))
            ss=a.T@v
            norm=v.square().sum(1,keepdim=True)
            dot=(v@ss.T)[u[:,None],c]
            avg=(dot-obs*norm)/den
            pen=(ss.square().sum(1)[c]-obs*(2*dot-norm))/(2*den.square())
            offset=offset+w[j]*(avg-pen)
        for seed in seeds:
            pop,cos,net,*_=batch(s,d,'test',seed)
            pred.append(metric(b*pop+l*cos+cal[s][str(seed)]['c']*net+offset.cpu().numpy()))
    y=np.stack(pred).reshape(len(ds),len(seeds),-1,3).swapaxes(0,1)
    n=y.shape[2]
    m=np.random.default_rng(2317).multinomial(n,np.full(n,1/n),size=3000).astype(float)
    result['mean_minus_base']=pair(y-vals['base'],m)
    f=np.asarray(freq)
    for k,mask in [('0',f==0),('1-5',(f>0)&(f<=5)),('6-20',(f>=6)&(f<=20)),('21+',f>20)]:
        if not mask.any(): continue
        lift=np.stack([(v-vals['base']).mean(0)[:,:,0] for v in [y,vals['cond']]],axis=2)
        result[k]=dict(n=int(mask.sum()),in_group=rnd(lift[mask].mean(0)),contribution=rnd((lift*mask[:,:,None]).mean((0,1))))
        print(s,k,result[k],flush=True)
    return result
if __name__=='__main__':
    prior=json.loads((out/'prior.json').read_text())
    dump('support.json',{s:analyze(s,prior[s]['weights']) for s in scenes})
