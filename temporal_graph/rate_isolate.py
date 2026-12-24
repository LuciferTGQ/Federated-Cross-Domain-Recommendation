"""Mechanism only. Replace the pooled part by zero or two models trained entirely outside the target."""
from rate_transfer import *
from wide_evaluate import graph_batch,order_ranks
from rate_ablate import view_ext
import time
@torch.no_grad()
def trial(d,tag,domains):
    start=time.time()
    w=np.load(bank/(tag+'_all_rates.npz'))
    own=w[d+'_sequenceLocal']
    other=np.mean([w[s+'_sequenceLocal'] for s in domains if s!=d],0)
    pool=w[d+'_sequenceFed']
    # Fixed equal weights, no fitted domain selection. The three-client arithmetic mean (avg)
    # and its identical local coefficient with all external terms zeroed (third) are also paired.
    cases=dict(own=own,poolHalf=(own+pool)/2,half=own/2,external=(own+other)/2,
               externalOnly=other,third=own/3,avg=(own+2*other)/3)
    big=d in names
    p=folder(d,4);z=panel_q(d,4)
    h=metadata(d,4)[1][z['ix']]
    history=z['x'];last=history[np.arange(len(history)),z['pos']]
    if big:graphs=[sp.load_npz(p/(k+'.npz')) for k in ['g','f','tau']]
    else:raw=[np.load(p/(k+'.npy'),mmap_mode='r') for k in ['readout','time']]
    profile,features=view(d,4)
    c_all=torch.as_tensor(z['c'],device=device,dtype=torch.long)
    allItems=torch.arange(features.size(0),device=device)[None,:]
    params={k:profile@tensor(v) for k,v in cases.items()}
    observations={k:[] for k in cases}
    for startRow in range(0,len(history),96):
        ix=slice(startRow,startRow+96)
        graph=graph_batch(features.size(0),z,graphs,h[ix],last[ix]) if big else tensor(np.concatenate([t[ix] for t in raw],2))
        c=c_all[ix]
        ii,jj=[torch.as_tensor(v,device=device) for v in h[ix].nonzero()]
        base=torch.bmm(graph,tensor(basis(d))[None,:,None].expand(len(graph),-1,-1)).squeeze(-1)
        base[ii,jj]=-torch.inf
        for name,q in params.items():
            logits=torch.addmm(base,q[ix],features.T)
            sample=logits.gather(1,c)
            full=1+((logits>sample[:,:1])|((logits==sample[:,:1])&(allItems<c[:,:1]))).sum(1)
            observations[name].append(torch.stack((order_ranks(sample,c),full)))
    ranks={k:torch.cat(v,1).cpu().numpy() for k,v in observations.items()}
    np.savez(bank/(d+'_isolate.npz'),**ranks)
    print(d,len(history),round(time.time()-start,1),[(k,np.round((100/v).mean(1),3).tolist()) for k,v in ranks.items()],flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    for tag,domains in [('douban',dom),('expanded',names)]:
        for d in domains:trial(d,tag,domains);gc.collect()
