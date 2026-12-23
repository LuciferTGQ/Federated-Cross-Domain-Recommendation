"""Separate snapshot recency and edge orientation at identical frozen weights."""
from route_catalog import *
@torch.no_grad()
def run(d,snapshots):
    b=build(idmap,d)
    x,y,c=b.s['test']
    zall=[]
    for seed in seeds:
        m=SeqHCDR(b,'stream').cuda().eval()
        m.load_state_dict(torch.load(out/f'silent{seed}'/'best.pt',weights_only=True,map_location='cpu')[dom.index(d)])
        z=m.predict(x,b.indices['test'],m.encode(b.frames[-1]))
        zall.append(m.logits(z,x,torch.arange(len(x),device=dev),(y>=0).sum(1)-1,3))
    scores=torch.stack(zall)
    w=json.loads((out/'weights.json').read_text())[d]['direction']
    coef=json.loads((export/'douban_pathgate.json').read_text())[d]['profile']
    cfg=json.loads((out/'readout.json').read_text())
    scale=tensor([cfg[f'silent{s}']['direction']['alpha'] for s in seeds])[:,None,None]
    obs={}
    for T,context in snapshots.items():
        ev.update(context)
        h=matrix(d,T)[0]
        u,hist,_=queries(d,h,'test')
        g,f=operators(d,h,T)
        freq=h.sum(0).A1
        mat=sp.csr_matrix((np.ones(sum(map(len,hist)),'f'),np.concatenate(hist),np.cumsum([0]+list(map(len,hist)))),shape=(len(u),len(freq)))
        mask=tensor(mat.toarray(),torch.bool)
        last=[a[-1] for a in hist]
        def log(v):return tensor(np.log1p(v.toarray()*100)).half().float()
        common=w[0]*tensor(np.log1p(freq)).half().float()+w[2]*log(mat@g)+w[4]*log(g[last])
        a=common+w[3]*log(mat@f)+w[5]*log(f[last])
        bwd=common+w[3]*log(mat@f.T.tocsr())+w[5]*log(f.T.tocsr()[last])
        def evaluate(k,bias):
            z=scores+scale*bias
            z.masked_fill_(mask[None,:,:],-torch.inf)
            vals=z.gather(2,c[None,:,:].expand(len(seeds),-1,-1))
            obs[str(T)+'_'+k]=torch.stack([1+(vals[:,:,1:]>vals[:,:,:1]).sum(2),1+(z>vals[:,:,:1]).sum(2)]).cpu().numpy()
        evaluate('local',a)
        evaluate('reverse',bwd)
        for S in snapshots:
            ext=0
            for weight,s in zip(coef,[s for s in dom if s!=d]):
                X=tensor(np.load(cache/f'{s}_{S}_factor.npy'))
                proto=(csr(h.T.tocsr())@X)/(tensor(freq)[:,None]+4).sqrt()
                ext=ext+weight*(8*(X[u]@proto.T)).half().float()
            evaluate('source'+str(S),a+ext)
            if S==T:evaluate('reverseSource',bwd+ext)
    np.savez(cache/(d+'_times.npz'),u=u,**obs)
    print(d,flush=True)
if __name__=='__main__':
    snapshot={end:dict(ev)}
    advance()
    snapshot[CUTOFF]=dict(ev)
    for d in dom:run(d,snapshot)
