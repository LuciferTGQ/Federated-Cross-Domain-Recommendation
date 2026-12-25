"""Same four trust inputs across snapshots. Study admission separately from first-place trust."""
from trust_confirm import (load,root,cd,fit,logits,threshold,duel,decision,controls,write,
    replace,switch,metrics,summarize,defaultdict,np,json)
from renew_votes import matched_shuffle,domains
from scipy.special import expit
from functools import lru_cache

@lru_cache(maxsize=9)
def support(year,d):
    # Only the last column (one historical activity scalar per mapped user)
    # is needed by a receiving client. The ID shuffle mirrors renew_votes.py.
    target=cd.load(year,d);rows=target['row'][target['y']>=0]
    result=[]
    for src in domains:
        if src==d:continue
        z=cd.load(year,src)
        _,a,b=np.intersect1d(target['uid'],z['uid'],return_indices=True)
        inv=np.full(len(target['uid']),-1,dtype=int)
        inv[a]=np.arange(len(a))
        ix=inv[rows]
        seed=517+year*100+domains.index(d)*10+domains.index(src)
        perm=matched_shuffle(np.diff(z['offset'])[b],seed)
        obs=np.exp2((z['day'].astype(float)-float(z['cut']))/365)
        mass=np.add.reduceat(obs,z['offset'][:-1])[b]
        conf=np.sqrt(mass/(mass+2))
        result.append(np.stack([conf[ix],conf[perm[ix]]])*(ix>=0)-.5)
    return np.stack(result,2)
def block(t,d,s,j):
    pair=load(t,d,s,j)
    if t=='amazon':
        rho=support(cd.origins[t][j],d)
        for p,v in zip(pair,rho):
            p.feature=p.feature.astype(float)
            p.feature[:,:,5]=v
    return pair
def rerank(p,L,q,method):
    # Membership on z+scaled votes. Use either those votes throughout, or the
    # original long ranking within and outside this set. No label enters a score.
    scale=np.minimum(1.,2*expit(L))
    if method.startswith('hard'):scale=(L>0).astype(float)
    if method=='mean':scale=np.broadcast_to((scale*(p.gate>0)).sum(1,keepdims=True)/(p.gate>0).sum(1,keepdims=True).clip(min=1),scale.shape)
    vote=p.A*scale[:,None,:]
    if method=='plain':vote=p.A
    if method.endswith('admit'):order=p.A
    else:order=vote
    mask=vote.sum(2)
    sl=np.lexsort((p.col,-p.z-mask),axis=1)[:,:10]
    member=np.zeros_like(p.col,dtype=bool)
    np.put_along_axis(member,sl,True,axis=1)
    z=p.z+order.sum(2)
    row=np.arange(len(z))
    best=sl[row,np.lexsort((np.take_along_axis(p.col,sl,1),-np.take_along_axis(z,sl,1)),axis=1)[:,0]]
    inc=order[row,best]-order[:,0]
    evidence=inc.clip(min=0)
    odds=(evidence*L).sum(1)/evidence.sum(1).clip(min=1.e-12)
    protect=member[:,0]&(best!=0)&(inc.sum(1)*np.exp(odds.clip(0,20))<=q)
    z[protect,0]+=1+np.ptp(z[protect],axis=1)
    k=p.y.clip(min=0)
    direct=(z>z[row,k,None])|((z==z[row,k,None])&(p.col<p.col[row,k,None]))
    higher=(member&~member[row,k,None])|((member==member[row,k,None])&direct)
    return np.where(p.y>=0,1+higher.sum(1),p.base)
def run(t,d,s,j,hist,p,w,tab):
    name=f'{t}_{d}_{s}_{j}'
    f=root/'unified'/name
    c=fit(hist,t,'prefix');L=logits(t,p,'prefix',c)
    q=threshold(hist[-1][1])
    f.with_suffix('.json').write_text(json.dumps(dict(q=q,model=c)))
    r,W,v,gap=duel(p)
    weak=decision(L,r,W,v,q)
    plain=v>q
    full,locked=switch(p)
    out=dict(local=p.base,long=full,lock=locked,threshold=replace(locked,full,r,plain),
             prefix=replace(locked,full,r,weak))
    checks=controls(p,r,v,gap,weak,plain)
    for k,g in checks.items():
        if g.dtype==bool:out[k]=replace(locked,full,r,g)
    for arm in ('soft','hard','mean','soft_admit','hard_admit'):
        out[arm]=rerank(p,L,q,arm)
    wrong=logits(t,w,'prefix',c)
    out['wrong']=rerank(w,wrong,q,'plain')
    out['soft_wrong']=rerank(w,wrong,q,'soft')
    # Identical sorting and membership with a second independent implementation.
    assert np.array_equal(out['prefix'],rerank(p,L,q,'plain'))
    np.savez(f.with_suffix('.npz'),**out)
    m={k:metrics(v) for k,v in out.items()}
    for k,g in checks.items():
        if g.dtype!=bool:
            y=m['lock'].copy();y[r]+=g[:,None]*(m['long'][r]-y[r])
            m[k]=y
    for k,g in [('prefix',weak),('threshold',plain)]:
        effect=1/full[r]-1/locked[r]
        tab['actions'].append([t,j,d,s,k,len(p.uid),len(r),g.sum(),sum(effect>0),sum(effect<0),
                                g[effect>0].sum(),g[effect<0].sum()])
    for k,a in out.items():
        tab['moves'].append([t,j,d,s,k,len(a),sum((a==1)&(p.base!=1)),sum((a!=1)&(p.base==1)),
           sum((a<=10)&(p.base>10)),sum((a>10)&(p.base<=10))])
    return m
def main():
    folder=root/'unified';folder.mkdir(exist_ok=True)
    tab=defaultdict(list)
    for t in ['amazon','douban','expanded']:
        stage={j:([],defaultdict(list),[]) for j in (4,5)}
        for d in cd.clients.get(t) or cd.domains(t):
            buff={j:[] for j in (4,5)}
            for s in cd.seeds:
                hist=[block(t,d,s,3)]
                for j in (4,5):
                    p,w=block(t,d,s,j)
                    ids,store,total=stage[j]
                    if not buff[j]:ids.append(p.uid);total.append(int(p.all_n))
                    else:assert np.array_equal(ids[-1],p.uid)
                    buff[j].append(run(t,d,s,j,hist,p,w,tab))
                    if j==4:hist.append((p,w))
            for j in (4,5):
                for k in buff[j][0]:stage[j][1][k].append(np.stack([r[k] for r in buff[j]]))
            print(t,d,flush=True)
        for j,(ids,store,total) in stage.items():summarize(t,j,ids,store,sum(total),tab)
    fields=dict(scores='data period domain arm seed MRR HR10 NDCG10',
       pairs='data period arm reference metric delta low high seed42 seed2026 seed2027 min_delete max_delete positive',
       actions='data period domain seed arm n contests open useful harmful open_useful open_harmful',
       moves='data period domain seed arm n new1 lost1 enter10 exit10')
    for key in tab:write(folder,key,fields[key],tab[key])
if __name__=='__main__':main()
