"""Read a single selected checkpoint including the scoring head. Compare fixed and recurrent temporal weights."""
from rate_train import *
from wide_evaluate import graph_batch,order_ranks
@torch.no_grad()
def evaluate(d,tag):
    start=time.time()
    big=d in names
    p=folder(d,4);z=panel_q(d,4)
    frame3=wide.frame(sp.load_npz(folder(d,3)/'h.npz'),3) if big else load(d,3).frame
    b=load_panel(d,4,tag,frame3)
    h=metadata(d,4)[1][z['ix']]
    history=b.x.cpu().numpy()
    last=history[np.arange(len(history)),b.pos.cpu().numpy()]
    if big:graphs=[sp.load_npz(p/(k+'.npz')) for k in ['g','f','tau']]
    else:raw=[np.load(p/(k+'.npy'),mmap_mode='r') for k in ['readout','time']]
    w=torch.as_tensor(basis(d),device=device)[None,:].expand(len(history),-1)
    params={k:(w,q) for k,q in b.coef.items()}
    if 'shrink' in sys.argv:params={}
    for seed in seeds:
        for mode in routes:
            loc=bank/tag/f'{mode}{seed}'
            m=rate_model(b,mode,seed)
            m.load_state_dict(torch.load(loc/(d+'.pt'),map_location='cpu',weights_only=True))
            m.eval()
            ivs=['real']+(['cut','wrong'] if mode=='rateCross' else ['cut'] if mode=='rateFed' else [])+['noID','sym','reverse']
            for iv in ivs:
                if iv in ['real','noID','sym','reverse']:u,e,_,r=m.embedding(b,iv)
                parts=[m.coefficients(b,ids,u,e,iv) for ids in torch.arange(len(history),device=device).split(512)]
                name=mode+str(seed)+('_'+iv if iv!='real' else '')
                params[name]=tuple(torch.cat(y) for y in zip(*parts))
            del m
    observations={k:[] for k in params}
    allItems=torch.arange(b.n,device=device)[None,:]
    for startRow in range(0,len(history),96):
        ix=slice(startRow,startRow+96)
        graph=graph_batch(b.n,z,graphs,h[ix],last[ix]) if big else torch.tensor(np.concatenate([t[ix] for t in raw],2),device=device,dtype=torch.float)
        c=b.c[ix]
        ii,jj=[torch.as_tensor(v,device=device) for v in h[ix].nonzero()]
        for name,(w,q) in params.items():
            logits=torch.bmm(graph,w[ix,:,None]).squeeze(-1)
            logits.addmm_(q[ix],b.features.T)
            logits[ii,jj]=-torch.inf
            sample=logits.gather(1,c)
            full=1+((logits>sample[:,:1])|((logits==sample[:,:1])&(allItems<c[:,:1]))).sum(1)
            observations[name].append(torch.stack((order_ranks(sample,c),full)))
    ranks={k:torch.cat(v,1).cpu().numpy() for k,v in observations.items()}
    np.savez(bank/(d+('_shrink.npz' if 'shrink' in sys.argv else '_rates.npz')),**ranks)
    print(d,len(history),round(time.time()-start,1),[(k,np.round((100/v).mean(1),3).tolist()) for k,v in ranks.items() if (k in ['base','sequenceLocal','sequenceBlend','cross'] or '42' in k) and '_' not in k],flush=True)
if __name__=='__main__':
    select_routes()
    for tag,domains in [('douban',dom),('expanded',names)]:
        if tag not in sys.argv:continue
        for d in domains:evaluate(d,tag);gc.collect()
