"""Rolling Amazon catalogs and a paired, CPU-only full-ranking audit.

Run at repo root after cover_catalog.py. Every 2017/2018 origin keeps the initial
training cohort and first overnight target, even when it cannot be scored. All
events in a day are simultaneous. Only a single representative is used to build
the daily training text. No post-origin event selects a catalog or a score.
"""
import gc,hashlib,json,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import scipy.sparse as sp

base=Path('private/amazon-expanded')
home=Path('private/coverage/rolling')
cuts={2017:17167,2018:17532}
audit=json.loads(Path('private/coverage/catalog_summary.json').read_text())['domains']
users=(base/'uids').read_bytes().splitlines()

def read(d,uid):
    with (base/d/'eligible.tsv').open('rb') as f:
        for row in f:
            u,b=row.rstrip().split(b'\t')
            if u in uid:yield u,uid[u],b
def histories(d):
    # One row per user-item pair in eligible.tsv (first occurrence only).
    src=base/d
    gids=np.array([int(a.split()[0]) for a in (src/'train_data.txt').read_bytes().splitlines()],'i')
    uid={users[g]:n for n,g in enumerate(gids)}
    old=(src/'catalog').read_bytes().splitlines()
    cnt=Counter()
    for _,_,b in read(d,uid):
        for v in b.split():
            i,t=v.rsplit(b':',1)
            day=int(t)
            if day<cuts[2018]:
                cnt[i]+=1 if day<cuts[2017] else 1<<20
    catalogs={};maps={};prefix={};tests={}
    for year in cuts:
        items={i for i,f in cnt.items() if ((f&1048575)+(f>>20 if year==2018 else 0))>=3}
        assert set(old)<=items
        catalog=old+sorted(items.difference(old))
        catalogs[year]=catalog
        maps[year]={i:n for n,i in enumerate(catalog)}
        prefix[year]=[None]*len(gids)
        tests[year]=[]
    del cnt,items
    # Use the same daily representative as the old builder, prior to catalog screening.
    for u,row,b in read(d,uid):
        events=[]
        for token in b.split():
            i,t=token.rsplit(b':',1)
            events.append((int(t),hashlib.sha256(b'42/'+u+b'/'+i).digest(),i))
        events.sort()
        for year,t in cuts.items():
            lookup=maps[year]
            history=[];prev=-1;had17=False
            for day,_,i in events:
                if day>=t:
                    if year==2017 or had17:
                        tests[year].append((row,day,i,lookup.get(i,-1)))
                    break
                if day>=cuts[2017]:had17=True
                if i in lookup:history.append((day,lookup[i],int(day!=prev)))
                prev=day
            prefix[year][row]=np.asarray(history,dtype='i')
    return gids,len(old),catalogs,prefix,tests

def save(d,year,gids,n0,catalog,rows,queries):
    p=home/str(year)/d;p.mkdir(exist_ok=True,parents=True)
    q,days,asin,label=zip(*sorted(queries))
    q=np.asarray(q,'i');label=np.asarray(label,'i');days=np.asarray(days,'i')
    ptr=np.r_[0,np.cumsum([len(a) for a in rows])]
    seq=np.concatenate(rows)
    assert np.max(seq[:,0])<cuts[year]<=np.min(days)
    assert np.min(np.bincount(seq[:,1],minlength=len(catalog)))>=3
    idx=np.full(len(gids),-1,'i');idx[q]=np.arange(len(q))
    np.savez(p/'prefix.npz',uid=gids,offset=ptr,day=seq[:,0],item=seq[:,1],representative=seq[:,2].astype(bool))
    np.savez(p/'targets.npz',row=q,uid=gids[q],target_day=days,asin=np.array(asin),item=label)
    (p/'catalog').write_bytes(b'\n'.join(catalog))
    (p/'num_items.txt').write_text(str(len(catalog))+'\n')
    check=audit[d]['windows'][year-2017]
    assert len(q)==check['total'] and (label>=0).sum()==check['catalogs']['rolling_same_users_3']['hits']
    assert ((label>=0)&(label<n0)).sum()==check['catalogs']['frozen']['hits']
    # Keep the last 32 representative days for the sequence encoder, separately
    # from dated full prefix events. The text contains covered queries only.
    train_days=[];test_days=[];lengths=[]
    with (p/'train_data.txt').open('w') as train,(p/'test_data.txt').open('w') as test:
        for row,(gid,r) in enumerate(zip(gids,rows)):
            day=r[r[:,2]>0][:,0:2][-32:]
            assert len(day)>=3 and (np.diff(day[:,0])>0).all()
            line=str(gid)+'\t'+'\t'.join(map(str,day[:,1]))
            train.write(line+'\n')
            train_days.append(day[:,0].tolist());lengths.append(len(day))
            k=idx[row]
            if k>=0 and label[k]>=0:
                assert label[k] not in r[:,1]
                test.write(line+'\t'+str(label[k])+'\n')
                test_days.append(train_days[-1]+[int(days[k])])
    for part,v in [('train',train_days),('test',test_days)]:
        (p/(part+'_days.json')).write_text(json.dumps(v))
    fingerprint={}
    for name in ['catalog','train_data.txt','test_data.txt','train_days.json','test_days.json','prefix.npz','targets.npz']:
        fingerprint[name]=hashlib.sha256((p/name).read_bytes()).hexdigest()
    rec=dict(origin=year,cut_utc_day=cuts[year],old_catalog=n0,items=len(catalog),users=len(gids),
             prefix_pairs=len(seq),last32_events=sum(lengths),targets=len(q),covered=int((label>=0).sum()),
             sha256=fingerprint)
    (p/'manifest.json').write_text(json.dumps(rec,indent=2))
    return p,rec,seq,ptr,q,label

def summary(ranks,mask):
    rows=[]
    for take in [np.ones(len(mask),bool),mask]:
        r=ranks[take]
        assert (r>0).sum()==mask.sum()
        valid=r>0;hit=valid&(r<=10);a=r.clip(min=1)
        rows.append(dict(n=len(r),hits10=int(hit.sum()),mrr=100*(valid/a).mean(),
                         hr=100*hit.mean(),ndcg=100*(hit/np.log2(1+a)).mean()))
    return dict(all=rows[0],covered=rows[1])

def score(year,n0,n,rows,p,rec,seq,ptr,q,label):
    """Common-item scores are exactly identical between the first two catalogs.
    Context is restricted to old daily winners, prior and peers use all past days.
    A separate intervention allows new items to appear in the query as well.
    """
    H=sp.csr_matrix((np.ones(len(seq),'f'),seq[:,1].copy(),ptr),shape=(len(rows),n))
    H.sort_indices()
    popularity=np.log1p(np.bincount(seq[:,1],weights=np.exp2(-(cuts[year]-seq[:,0])/365.),minlength=n)).astype('f')
    # Unit length columns. Dots correspond to item cosine co-occurrence.
    Z=H.multiply(H.sum(0).A1.astype('f')**(-.5)).tocsr()
    T=Z.T.tocsr()
    modes=['pop_old','pop_wide','knn_old','knn_wide','knn_wide_context']
    ranks={k:np.zeros(len(q),'i') for k in modes}
    products=np.arange(n,dtype='i')
    # Restrict evaluation work to catalog-available targets, keeping misses at zero.
    eval_ix=np.flatnonzero(label>=0)
    for start in range(0,len(eval_ix),64):
        use=eval_ix[start:start+64];ids=q[use];target=label[use]
        obs=H[ids].tocoo()
        def rank(a,stem,wide_only=False):
            a[obs.row,obs.col]=-np.inf
            ref=a[np.arange(len(ids)),target][:,None]
            assert np.isfinite(ref).all()
            higher=(a>ref)|((a==ref)&(products<target[:,None]))
            if wide_only:ranks[stem][use]=1+higher.sum(1)
            else:
                m=target<n0
                ranks[stem+'_old'][use[m]]=1+higher[m,:n0].sum(1)
                ranks[stem+'_wide'][use]=1+higher.sum(1)
        rank(np.broadcast_to(popularity,(len(ids),n)).copy(),'pop')
        for width in [n0,n]:
            idx=[];vals=[];offset=[0]
            for r in ids:
                h=rows[r];recent=h[(h[:,2]==1)&(h[:,1]<width),1][-4:]
                w=np.exp2(-np.arange(len(recent)-1,-1,-1)/2)
                vals.extend(w/w.sum());idx.extend(recent);offset.append(len(idx))
            Q=sp.csr_matrix((np.asarray(vals,'f'),np.asarray(idx,'i'),np.asarray(offset,'i')),shape=(len(ids),n))
            x=((Q@T)@Z).toarray()
            np.log1p(x*100.,out=x)
            x+=popularity
            if width==n0:rank(x,'knn')
            else:rank(x,'knn_wide_context',True)
    np.savez(p/'ranks.npz',**ranks)
    old=(label>=0)&(label<n0);extra=label>=n0
    result={}
    for key,r in ranks.items():
        mask=old if key.endswith('_old') else label>=0
        assert np.array_equal(r>0,mask)
        row=summary(r,mask)
        row.update(hits_original=int(((r>0)&(r<=10)&old).sum()),hits_added=int(((r>0)&(r<=10)&extra).sum()))
        result[key]=row
    rec['scores']=result
    (p/'scores.json').write_text(json.dumps(result,indent=2))
    return ranks
def main():
    begin=time.time()
    home.mkdir(exist_ok=True,parents=True)
    report={};allr={y:defaultdict(list) for y in cuts}
    for d in audit:
        gids,n0,catalogs,prefix,tests=histories(d)
        report[d]={}
        for y in cuts:
            n=len(catalogs[y])
            p,rec,seq,ptr,q,label=save(d,y,gids,n0,catalogs[y],prefix[y],tests[y])
            ranks=score(y,n0,n,prefix[y],p,rec,seq,ptr,q,label)
            report[d][y]=rec
            for k,v in ranks.items():allr[y][k].append(v)
            print(d,y,rec['items'],rec['targets'],rec['covered'],{k:r['all']['hits10'] for k,r in rec['scores'].items()},round(time.time()-begin,1),flush=True)
            del seq,ptr,q,label
        del gids,catalogs,prefix,tests
        gc.collect()
    summary_all={}
    for y in cuts:
        summary_all[y]={}
        for k,vs in allr[y].items():
            r=np.concatenate(vs)
            m=summary(r,r>0)
            for part in ['all','covered']:
                m[part]['domain_mean']={a:np.mean([report[d][y]['scores'][k][part][a] for d in report]) for a in ('mrr','hr','ndcg')}
            summary_all[y][k]=m
            print(y,k,'all then covered',np.round([[m[j][z] for z in ['mrr','hr','ndcg']] for j in ['all','covered']],4).tolist(),flush=True)
    spec=dict(users='Original expanded training accounts per domain, same global integer IDs as private/amazon-expanded/uids. Not a domain intersection.',
        catalog='Preserve old IDs, append sorted ASINs with support >=3 distinct original training users before UTC origin. Full histories include same-day ties.',
        sequence='prefix.npz: CSR by domain train row, flat item/day/representative, uid gives global ID. Item IDs are zero-based lines of catalog. Simultaneous events must not be treated as ordered. Text uses last 32 representative days, SHA256(42/user/ASIN) before catalog filtering. An item available only outside these representatives needs a separate training or statistical path.',
        targets='targets.npz: row, uid, target_day, asin, item=-1 when uncovered. First daily representative on/after cutoff. Later requires 2017 activity. Never roll forward a target. test_data.txt contains covered targets only. No sampled negatives. Never train on targets.npz.',
        score='Catalog-only intervention, no learned parameters. All prefix days on both sides. Rank by log(1+sum(2^(-age/365))) with optional log(1+100*weighted mean item cosine) over last four old representative items, two-step half-life. knn_wide_context also expands context. Exclude all prior known items. Tie by smaller item ID. Ranks 0 denote unavailable. Summary is micro unless domain_mean.',
        model_selection='No independent validation set materialized. For future training choose settings at an earlier origin with its own catalog before refitting. Later forecast can see completed 2017 interactions.')
    report_out=dict(schema=spec,domains=report,summary=summary_all,seconds=round(time.time()-begin,1))
    (home/'summary.json').write_text(json.dumps(report_out,indent=2))
    print('seconds',report_out['seconds'],flush=True)
if __name__=='__main__':main()
