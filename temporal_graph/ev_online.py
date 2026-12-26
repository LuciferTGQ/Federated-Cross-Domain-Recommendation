"""Prequential send/receive decision based only on closed feedback.
At the mid-quarter forecast, assess how earlier frozen recommendations
performed up to (not including) today. No fitting on current-window targets.
"""
from ev_mirror import *
from ev_short import plan
from collections import defaultdict
from sparse_summary import metrics
from rel_report import compare
import csv,hashlib
old={'ar17':('a17',{52:42,53:43}),'return':('a18',{22:6}),
     'dr16':('d16',{30:7,31:8}),'dr17':('d17',{32:9})}
new={'fast17':('a17',{62:42,63:43}),'fast18':('a18',{23:6}),
     'fastd16':('d16',{33:7,34:8}),'fastd17':('d17',{35:9})}
base=home/'online'
def frozen(tag,s,d,j):
    p=load_choice(tag,s,d,j,False)
    def weights(sub):
        doc=json.loads((home/(sub+'_models')/tag/f'{s}.json').read_text())
        assert doc['through']<p.cut
        return {k:gpu(np.array(a['coef'],'f')) for k,a in doc.items() if isinstance(a,dict)}
    a=weights('choice');b=weights('mirror')
    z=p.anchor
    h=[forecast(p,a['element'],'element',w)-z for w in [False,True]]
    p=freeze(mirror(p),b['twin'])
    t=p.anchor
    r=[forecast(p,b['plus'],'element',w)-t for w in [False,True]]
    p.z,p.t,p.h,p.rise=z,t,h,r
    return p
def evidence(p,score,alt,idx,closed):
    # Both experts retain the same outside-512 rank and mass. Ignore labels
    # outside the slate. The query's own forecast is removed from the domain
    # summary before counting its individual feedback.
    def ll(x):
        return x.log_softmax(1).gather(1,p.target[:,None].clamp(max=511)).flatten()
    change=torch.where(closed,ll(alt)-ll(score),0.)
    mine=torch.cat((change,change.new_zeros(1)))[idx]
    area=(change.sum()-mine)/torch.sqrt(1+(change.square().sum()-mine.square()).clamp_min(0))
    return area.clamp(-3,3),mine
@torch.no_grad()
def evaluate(test,tag,s,d,j,k):
    fn=base/test/str(s)/f'{d}{j}.npz'
    if fn.exists():return
    prev=frozen(tag,s,d,k);p=frozen(tag,s,d,j)
    eligible=(prev.day<p.cut)&(prev.target.cpu().numpy()<512)
    ok=gpu(eligible).bool()
    assert prev.cut<p.cut and np.all(prev.day[eligible]<p.cut)
    look={u:q for q,u in enumerate(prev.uid) if prev.day[q]<p.cut}
    ix=np.array([look.get(u,-1) for u in p.uid])
    has=(ix>=0)&eligible[ix]
    idx=gpu(ix).long()
    def merge(x,y,w):
        return x+w[:,None]*(y-x)
    # Identical past local evidence and blended anchor in all paired comparisons.
    prior,feedback=evidence(prev,prev.z,prev.t,idx,ok)
    w=(prior+feedback).sigmoid()
    local=merge(p.z,p.t,w)
    def amount(b):
        # Use a fixed 50/50 reference mix to assess transfer before choosing
        # local experts. No label-trained features in the intervening interval.
        start=.5*(prev.z+prev.t)
        domain,own=evidence(prev,start,start+.5*(prev.h[b]+prev.rise[b]),idx,ok)
        return (domain+own).sigmoid(),domain.sigmoid(),own.sigmoid()
    user,group,personal=amount(0)
    null=amount(1)[0]
    real,swap=[merge(p.h[b],p.rise[b],w) for b in [0,1]]
    out={'uid':p.uid,'active':p.active,'feedback':has,'local_mix':w.cpu().numpy(),'trust':user.cpu().numpy(),
         'domain_trust':group.cpu().numpy(),'history_n':np.full(len(p.uid),int(ok.sum()),'i')}
    for name,L in dict(prior_local=p.base,calibrated=p.base1,local2=p.z,twin=p.t,plus=p.t+p.rise[0],
        blend=local,full=local+real,half=local+.5*real,domain=local+group[:,None]*real,
        account=local+personal[:,None]*real,online=local+user[:,None]*real,
        online_swap=local+user[:,None]*swap,wrong_history=local+null[:,None]*swap).items():
        out[name]=rank(p,L)
    # Shuffle exactly the same amount within period, domain, receipt type and
    # prior feedback availability. Separate user identity from activity selection.
    cls=p.cases[0].status.cpu().numpy()+has*4
    bins=[np.flatnonzero(cls==q) for q in np.unique(cls)]
    rng=np.random.default_rng(1203+j+17*s);draws=[]
    for _ in range(64):
        ii=np.arange(len(ix))
        for ids in bins:ii[ids]=rng.permutation(ids)
        draws.append(rank(p,local+user[gpu(ii).long(),None]*real))
    out['random']=np.stack(draws)
    fn.parent.mkdir(exist_ok=True,parents=True);np.savez_compressed(fn,**out)
    print(test,s,d,j,len(ix),int(ok.sum()),has.sum(),round(float(w.mean()),4),round(float(user.mean()),4),flush=True)
def aggregate(pack):
    table=defaultdict(list)
    for scope,tags in pack.items():
        parts=defaultdict(list)
        for key in tags:
            tag,jobs=(old|new)[key]
            for d,j in frames(tag,jobs):
                for s in seeds:
                    with np.load(base/key/str(s)/f'{d}{j}.npz') as f:
                        table['coverage'].append([scope,key,d,j,s,len(f['uid']),int(f['history_n'][0]),int(f['feedback'].sum()),
                              f['local_mix'].mean(),f['trust'].mean(),f['trust'].std(),np.abs(f['trust']-f['domain_trust']).mean()])
                        for name in f:parts[s,name].append(f[name])
        data={k:np.stack([np.concatenate(parts[s,k],-1) for s in seeds]) for q,k in parts if q==42}
        uid=data.pop('uid')[0];act=data.pop('active')[0];has=data.pop('feedback')[0]
        for k in ['history_n','local_mix','trust','domain_trust']:del data[k]
        m={k:metrics(v).mean(1) if v.ndim==3 else metrics(v) for k,v in data.items()}
        for g,mask in [('all',np.ones(len(uid),bool)),('active',act),('inactive',~act),('feedback',has),('no_feedback',~has)]:
            if mask.sum()<2:continue
            x={k:v[:,mask] for k,v in m.items()}
            for k,v in x.items():table['results'].append([scope,g,k,mask.sum(),*v.mean((0,1))])
            pairs=[('blend','local2'),('blend','twin'),('plus','twin'),('full','blend'),('half','blend'),('domain','blend')]
            pairs.extend(('online',k) for k in ['local2','twin','plus','blend','full','half','domain','random','online_swap','wrong_history'])
            if any((v!=x['local2']).any() for v in x.values()):
                compare(scope,g,x,uid[mask],table,pairs)
    return table
def run(part):
    cfg=new if part=='short' else old
    for test,(tag,jobs) in cfg.items():
        for s in seeds:
            for d,j in frames(tag,jobs):evaluate(test,tag,s,d,j,jobs[j])
    groups={'amazon':list(cfg)[:2],'douban':list(cfg)[2:]}
    result=aggregate(groups|{k:[k] for k in cfg})
    for k,head in [('coverage','scope test domain period seed n earlier_in512 own_in512 local_mix trust sd_trust abs_change'),
                   ('results','scope group arm n MRR HR10 NDCG10'),('pairs','scope group n accounts arm reference metric delta low high seed42 seed2026 seed2027 min_delete max_delete')]:
        with (base/(part+'_'+k+'.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(head.split());w.writerows(result[k])
if __name__=='__main__':
    for arg in sys.argv[1:]:run(arg)
