"""Apply reliability to the complete log evidence instead of to the centroid. Exploratory."""
from learn import *
from validate import learn,run
def fit_score(s,d,x,vs):
    tr=torch.cat(list(episodes(s,d,x,vs,controls='score'))).double()
    a,b=coeff[s][d]['local']
    raw=tr[:,:,0]*a+tr[:,:,1]*b
    order=(raw+torch.rand(raw.shape,device='cuda',dtype=torch.double)*1e-9).topk(20,1).indices
    sel=(order==0).any(1)
    idx=order[sel].sort(1).values
    near=tr[sel].gather(1,idx.unsqueeze(-1).expand(-1,-1,tr.shape[2]))
    return fit([(near,.8),(tr,.2)],tr.shape[2],learn[s][d]['base'])
@torch.no_grad()
def work(s,split):
    ds=scenes[s]
    xs={d:train_matrix(data(s,d)) for d in ds}
    vs={d:source_view(x) for d,x in xs.items()}
    weights={} if split=='valid' else json.loads((out/'confidence-valid.json').read_text())[s]['weights']
    both=[]
    for d,x in xs.items():
        if split=='valid':weights[d]=fit_score(s,d,x,[vs[k] for k in srcs(s,d)])
        a=tensor(x.toarray())
        ids=tensor(np.array(get(panel(s,d,split),'ids'),dtype=np.int64))
        u=torch.arange(len(ids),device='cuda')
        obs=a[u[:,None],ids]
        f=a.sum(0)[ids]-obs
        b,l,*w=weights[d]
        ext=0.
        for j,k in enumerate(srcs(s,d)):
            m=ItemEvidence(x,vs[k])
            z,ss,norm,sq=map(tensor,(m.z,m.sums,m.norm,m.sq))
            dot=(z@ss.T)[u[:,None],ids]
            pen=.5*(sq[ids]-obs*(2*dot-norm[:,None]))/f.clamp_min(1)
            ext+=w[j]*(dot-obs*norm[:,None]-pen)/(f+float(m.kappa))
        for seed in seeds:
            pop,cos,net,*_=batch(s,d,split,seed)
            base=b*pop+l*cos+cal[s][str(seed)]['c']*net
            both.append(metric(base+ext.cpu().numpy()))
        print(d,weights[d],flush=True)
        del a,ext
    result=info(np.stack(both).reshape(len(ds),len(seeds),-1,3).swapaxes(0,1))
    print(s,split,result['avg'],flush=True)
    return dict(weights=weights,result=result)
if __name__=='__main__':
    torch.manual_seed(413)
    for split in sys.argv[1:]:
        dump('confidence-'+split+'.json',{s:work(s,split) for s in scenes if split!='clean' or s=='FKCB'})
