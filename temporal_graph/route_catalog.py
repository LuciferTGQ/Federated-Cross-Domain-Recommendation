"""Use full rankings for frozen and updated readout graphs; keep all model weights fixed."""
from route_refresh import *
from hcdr_seq import SeqHCDR,build
@torch.no_grad()
def catalog(d,t,draws):
    b=build(idmap,d)
    seeds=[42,2026,2027]
    tag='silent' if corp=='douban' else 'localStream'
    parent=out if corp=='douban' else base
    x,y,c=b.s['test']
    rows=torch.arange(len(x),device=dev)
    scores=[]
    for seed in seeds:
        m=SeqHCDR(b,'stream').cuda().eval()
        m.load_state_dict(torch.load((cache/'models' if corp=='amazon3' and seed!=42 else parent)/f'{tag}{seed}'/'best.pt',weights_only=True,map_location='cpu')[dom.index(d)])
        z=m.predict(x,b.indices['test'],m.encode(b.frames[-1]))
        scores.append(m.logits(z,x,rows,(y>=0).sum(1)-1,3))
    logits=torch.stack(scores)
    H={s:matrix(s,t)[0] for s in dom}
    h=H[d]
    u,hist,_=queries(d,h,'test')
    g,fwd=operators(d,h,t)
    freq=h.sum(0).A1
    trend=np.log((matrix(d,t)[1].sum(0).A1+1)/(freq+2))
    n=len(freq)
    mat=sp.csr_matrix((np.ones(sum(map(len,hist)),'f'),np.concatenate(hist),np.cumsum([0]+list(map(len,hist)))),shape=(len(u),n))
    last=[a[-1] for a in hist]
    mask=tensor(mat.toarray(),torch.bool)
    def log(a):return tensor(np.log1p(a.toarray()*100)).half().float()
    features=[tensor(v).half().float()[None,:] for v in [np.log1p(freq),trend]]+[log(v) for v in [mat@g,mat@fwd,g[last],fwd[last]]]
    fit=json.loads((out/'weights.json').read_text())[d]
    cfg=json.loads((out/'readout.json').read_text())
    if corp=='amazon3':cfg.update(json.loads((export/'amazon3_training.json').read_text()))
    def graph(kind):
        a=tensor([cfg[tag+str(s)][kind]['alpha'] for s in seeds])[:,None,None]
        return sum(w*v for w,v in zip(fit[kind],features)),a
    lo,alpha=graph('direction')
    bag,ab=graph('unordered')
    obs={}
    def evaluate(k,bias,a=alpha):
        z=logits+a*bias
        z.masked_fill_(mask[None,:,:],-torch.inf)
        yt=z[:,rows,c[:,0]]
        sr=z.gather(2,c[None,:,:].expand(len(seeds),-1,-1))
        obs[k]=torch.stack([1+(sr[:,:,1:]>yt[:,:,None]).sum(2),1+(z>yt[:,:,None]).sum(2)]).cpu().numpy()
    evaluate('local',lo)
    evaluate('bag',bag,ab)
    if corp=='douban':
        style=json.loads((export/'style.json').read_text())[d]
        states={s:profiles(s,t) for s in dom}
        L,E=design(d,'test',states,0)
        def modulation(x,w):
            val=tensor(x@np.asarray(w,'f'))
            return sum(v*val[:,j:j+1] for j,v in enumerate(features))
        own=lo+modulation(L,style['local'])
        joint=own+modulation(E,style['external'])
        evaluate('personal',own)
        evaluate('style',joint)
    ids=np.asarray(list(ev[d]))

    ss=[]
    route_params=json.loads((export/(corp+'_pathgate.json')).read_text())[d]
    coef=route_params['profile']
    # Candidate-specific suppression or amplification from forward support only.
    strength=torch.tanh(features[3]+features[5])
    gated=route_params['gate']
    for j,s in enumerate(dom):
        if d==s:continue
        z=message(s,t,H[s])
        proto=(csr(h.T.tocsr())@z)/(tensor(freq)[:,None]+4).sqrt()
        ss.append((j,z,proto.T,H[s].sum(1).A1))
    for perm in range(draws+1):
        ext=0;cond=0;loo=0
        for w,(j,z,proto,length) in zip(coef,ss):
            ix=u
            if perm:
                gen=torch.Generator(device=dev).manual_seed(1000*perm+j)
                label=np.arange(len(length))
                for k in range(1,17):
                    pool=ids[length[ids]==k]
                    if len(pool):label[pool]=pool[torch.randperm(len(pool),device=dev,generator=gen).cpu().numpy()]
                ix=label[u]
            response=(8*(z[ix]@proto)).half().float()
            k=0 if j==ss[0][0] else 1
            cond=cond+(gated[k]+gated[k+2]*strength)*response
            ext=ext+w*response
            if not perm:
                # Former train items can fall outside the 16-step visible query prefix.
                self_weight=8*z[u].square().sum(1)
                own_score=self_weight[:,None]*tensor(h[u].toarray())/(tensor(freq)[None,:]+4).sqrt()
                loo=loo+w*(response-own_score)
        evaluate('profile'+str(perm),lo+ext)
        evaluate('gate'+str(perm),lo+cond)
        if not perm:
            evaluate('excludeSelf',lo+loo)
            evaluate('gateBag',bag+cond,ab)
            evaluate('profileBag',bag+ext,ab)
            if corp=='douban':evaluate('combo',joint+ext)
    o=sum((length[u]>0).astype(int) for j,z,proto,length in ss)>0
    name='loo' if draws==0 else ('catalog' if corp=='douban' else 'catalog3')
    np.savez(cache/f'{d}_{t}_{name}.npz',u=u,o=o,**obs)
    print(d,t,[(k,np.round((100/obs[k]).mean((1,2)),3)) for k in ['local','profile0','gate0','bag','profileBag']],flush=True)
if __name__=='__main__':
    for t in ([end,CUTOFF] if corp=='douban' and int(sys.argv[1]) else [end]):
        if t==CUTOFF:advance()
        for d in dom:catalog(d,t,int(sys.argv[1]))
