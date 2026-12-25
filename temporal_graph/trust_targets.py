"""Frozen serving scores. Stress tests for the arbitrary one-item choice within a day.
Secondary future-day targets do not alter or update the model.
"""
from trust_confirm import (load,root,cd,logits,duel,decision,write,metrics,bootstrap,json,np,defaultdict)
from shift_style import raw
from pathlib import Path
def labels(t,d,j,p):
    if t=='amazon':
        year=cd.origins[t][j]
        z=cd.load(year,d);good=z['y']>=0
        when=z['target_day'][good];truth=z['y'][good]
        assert np.array_equal(z['uid'][z['row'][good]],p.uid)
        home=Path('private/amazon-expanded')
        catalog=(Path('private/renew/frames')/str(year)/d/'catalog').read_bytes().splitlines()
        items={v:k for k,v in enumerate(catalog)}
        users=(home/'uids').read_bytes().splitlines()
        query={users[k]:i for i,k in enumerate(p.uid)}
        triples=[]
        with (home/d/'eligible.tsv').open('rb') as stream:
            for line in stream:
                u,b=line.rstrip().split(b'\t')
                if u not in query:continue
                r=query[u]
                for v in b.split():
                    key,ts=v.rsplit(b':',1)
                    if int(ts)>=when[r] and key in items:triples.append((r,items[key],int(ts)))
        row,item,day=np.asarray(triples).T
    else:
        # q.ids are training-row indices. The aligned integer account is different
        # from the original Douban user code used in the raw records.
        q=np.load(cd.source/t/f'{d}{j}'/'q.npz')
        truth=q['c'][:,0]
        U,N,u,i,ts=raw(t,d)
        rowmap=np.full(U,-1);rowmap[q['ids']]=np.arange(len(truth))
        keep=(rowmap[u]>=0)&(ts>=cd.cut(t,j))
        row=rowmap[u[keep]];item=i[keep];day=ts[keep]
        hit=item==truth[row]
        when=np.zeros(len(truth),int)
        when[row[hit]]=day[hit]
        assert (when>=cd.cut(t,j)).all()
        if j==4:assert np.array_equal(when,cd.dates(t,d,j)[1])
    on=day==when[row]
    assert np.array_equal(np.sort(row[on&(truth[row]==item)]),np.arange(len(truth)))
    # The original forecast may extend beyond the next origin; its first day
    # is retained. Further dated observations stop before the next origin.
    until=cd.cut('expanded' if t=='amazon' else t,5) if j==4 else (17897 if t=='amazon' else 17167)
    future=(day>when[row])&(day<until)
    r,a,k=row[future],item[future],day[future]
    order=np.lexsort((k,r))
    r,a,k=r[order],a[order],k[order]
    ix=np.r_[True,np.diff(r)!=0];step=np.cumsum(np.r_[True,(np.diff(r)!=0)|(np.diff(k)!=0)])
    use=(step-np.maximum.accumulate(step*ix))<3
    return dict(first=(row[on],item[on]),others=(row[on&(truth[row]!=item)],item[on&(truth[row]!=item)]),
                later=(r[use],a[use]))
def lists(t,d,s,j,p):
    cfg=json.loads((root/'confirm'/f'{t}_{d}_{s}_{j}.json').read_text())
    r,W,v,gap=duel(p)
    full=np.lexsort((p.col,-p.z-p.m),axis=1)
    ans=dict(local=p.col,long=np.take_along_axis(p.col,full,axis=1))
    for k in ['threshold','prefix','support']:
        keep=v>cfg['q'] if k=='threshold' else decision(logits(t,p,k,cfg['models'][k]),r,W,v,cfg['q'])
        idx=r[~keep]
        perm=full.copy()
        pos=(full[idx,:10]==0).argmax(1)
        shift=np.arange(10)[None,:]
        perm[idx,:10]=np.take_along_axis(full[idx,:10],np.where(shift==0,pos[:,None],shift-(shift<=pos[:,None])),1)
        ans[k]=np.take_along_axis(p.col,perm,axis=1)
    return ans
def score(cols,labels):
    r,k=labels
    m=np.bincount(r,minlength=len(cols))
    hits=np.zeros_like(cols,dtype=bool)
    for i in range(0,len(r),8192):
        sl=slice(i,i+8192)
        rows,c=np.nonzero(cols[r[sl]]==k[sl,None])
        hits[r[sl][rows],c]=True
    first=hits.argmax(1)+1
    a=metrics(first)
    a[~hits.any(1)]=0
    discount=1/np.log2(2+np.arange(10))
    a[:,2]=100*(hits[:,:10]@discount)/discount.cumsum()[m.clip(1,10)-1]
    return a[m>0]
def run():
    dest=root/'targets';dest.mkdir(exist_ok=True)
    info=[];rows=[];pairs=[]
    for t in cd.clients:
        for j in [4,5]:
            grouped=defaultdict(lambda:defaultdict(list));idlist=defaultdict(list)
            for d in cd.clients[t]:
                obs=defaultdict(lambda:defaultdict(list))
                for s in cd.seeds:
                    p=load(t,d,s,j)[0]
                    if s==42:
                        cases=labels(t,d,j,p)
                        for label,(r,item) in cases.items():
                            num=np.bincount(r,minlength=len(p.y))
                            info.append([t,j,d,label,len(num),int(sum(num>0)),len(r),int(sum(num>1))])
                            idlist[label].append(p.uid[num>0])
                    ranks=lists(t,d,s,j,p)
                    with np.load(root/'confirm'/f'{t}_{d}_{s}_{j}.npz') as f:
                        for k,cols in ranks.items():
                            y=p.col[np.arange(len(p.y)),p.y.clip(min=0)]
                            rank=1+(cols==y[:,None]).argmax(1);use=p.y>=0
                            assert np.array_equal(rank[use],f[k][use])
                            for label,pair in cases.items():obs[label][k].append(score(cols,pair))
                for label in obs:
                    for k,x in obs[label].items():
                        grouped[label][k].append(np.stack(x))
                        rows.append([t,j,d,label,k,*np.mean(x,axis=(0,1))])
                print(t,j,d,flush=True)
            for label,arms in grouped.items():
                avg={k:[x.mean(0) for x in v] for k,v in arms.items()}
                if any(len(x)==0 for x in avg['local']):continue
                point,b=bootstrap(idlist[label],avg,list(avg))
                for k,v in arms.items():
                    macro=np.mean([x.mean(1) for x in v],0)
                    rows.append([t,j,'macro',label,k,*macro.mean(0)])
                    if k=='local':continue
                    for ref in (['local','threshold','long'] if k=='prefix' else ['local']):
                        dif=macro-np.mean([x.mean(1) for x in arms[ref]],0)
                        for i,m in enumerate(['MRR128','HR10','NDCG10']):
                            pairs.append([t,j,label,k,ref,m,point[k][i]-point[ref][i],
                                *np.percentile(b[k][:,i]-b[ref][:,i],[2.5,97.5]),*dif[:,i]])
    write(dest,'counts','data period domain target n eligible positives multi',info)
    write(dest,'scores','data period domain target arm MRR128 HR10 NDCG10',rows)
    write(dest,'pairs','data period target arm reference metric delta low high seed42 seed2026 seed2027',pairs)
if __name__=='__main__':run()
