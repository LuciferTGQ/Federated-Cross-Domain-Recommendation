"""Expanded Amazon. Score every item after all validation choices, with the matched 999 panel."""
from wide_train import *
def order_ranks(val,ids):
    return 1+((val>val[:,:1])|((val==val[:,:1])&(ids<ids[:,:1]))).sum(1)
def graph_batch(n,z,graphs,u,last_ids):
    length=u.shape[0]
    graph=torch.zeros(length,n,9,device=device)
    for j,v in [(0,np.log1p(z['count'])),(5,z['trend']),(6,z['fast'])]:
        graph[:,:,j]=torch.tensor(v.astype('f2'),device=device)
    for j,op in enumerate(graphs):
        col=[1,2,7][j]
        for k,val in [(col,u@op),(col+(2 if col<7 else 1),op[last_ids])]:
            v=val.tocoo()
            graph[torch.as_tensor(v.row,device=device),torch.as_tensor(v.col,device=device),k]=torch.as_tensor(np.log1p(100*v.data).astype('f2'),device=device).float()
    return graph
@torch.no_grad()
def run(d,seeds,modes):
    start=time.time()
    # The ID encoder stays at training end. Item rates, histories and transition matrices roll forward.
    p=cache/f'{d}4'
    b=panel(d,4,frame(sp.load_npz(cache/f'{d}3'/'h.npz'),3))
    params={};meta={}
    for seed in seeds:
        for mode in modes:
            loc=locations(mode,seed)
            m=init(b,mode,seed)
            m.load_state_dict(torch.load(loc/(d+'.pt'),map_location='cpu',weights_only=True))
            meta[f'{mode}{seed}']=json.loads((loc/'valid.json').read_text())
            interventions=['real']
            if mode in ['pulse','fedRate']:interventions+=['sym','reverse','noID']
            if mode in ['pulse','linked']:interventions+=['wrong','cut']
            for iv in interventions:
                name=mode+str(seed)+('_'+iv if iv!='real' else '')
                _,w,q,r=predict(m,b,iv)
                params[name]=w,q,r.T.contiguous()
            del m
    for k,theta in json.loads((export/'wide_init.json').read_text())[d].items():
        params[k]=torch.tensor(theta,device=device,dtype=torch.float)[None,:].expand(len(b.x),-1),None,None
    h=sp.load_npz(p/'h.npz')[b.ix.cpu().numpy()]
    history=b.x.cpu().numpy()
    last=history[np.arange(len(history)),b.pos.cpu().numpy()]
    z=np.load(p/'queries.npz')
    graphs=[sp.load_npz(p/(k+'.npz')) for k in ['g','f','tau']]
    observations={k:[] for k in params}
    allItems=torch.arange(b.n,device=device)[None,:]
    for startRow in range(0,len(b.x),96):
        ix=slice(startRow,startRow+96);u=h[ix]
        graph=graph_batch(b.n,z,graphs,u,last[ix])
        c=b.c[ix]
        ii,jj=[torch.as_tensor(v,device=device) for v in u.nonzero()]
        for name,(w,q,r) in params.items():
            logits=torch.bmm(graph,w[ix,:,None]).squeeze(-1)
            if q is not None:logits.addmm_(q[ix],r)
            logits[ii,jj]=-torch.inf
            sample=logits.gather(1,c)
            full=1+((logits>sample[:,:1])|((logits==sample[:,:1])&(allItems<c[:,:1]))).sum(1)
            observations[name].append(torch.stack((order_ranks(sample,c),full)))
    ranks={k:torch.cat(v,1).cpu().numpy() for k,v in observations.items()}
    np.savez(result/(d+'_test.npz'),u=z['uid'][z['ix']],sources=np.load(p/'context.npz')['sources'],**ranks)
    print(d,len(history),round(time.time()-start,1),[(k,np.round((100/v).mean(1),3).tolist()) for k,v in ranks.items() if ('42' in k or k=='time') and '_' not in k],flush=True)
    (export/'wide_training.json').write_text(json.dumps(meta,indent=1))
if __name__=='__main__':
    for d in names:run(d,[int(j) for j in sys.argv[1].split(',')],sys.argv[2:]);gc.collect()
