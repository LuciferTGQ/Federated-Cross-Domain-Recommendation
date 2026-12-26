"""Post-hoc within-domain & within-account diagnostics. No fitting or threshold selection."""
from ev_online import *
def measures(p):
    # 512-log-probability diagnostics only on in-slate targets, as in training.
    def memo(L):
        lp=L.log_softmax(1).gather(1,p.target.clamp(max=511)[:,None]).flatten().cpu().numpy()
        return lp,rank(p,L)
    q=p.target.cpu().numpy()<512
    ll,local=memo(p.t);real,rc=memo(p.t+p.rise[0]);wrong,rw=memo(p.t+p.rise[1])
    der=p.rise[0].gather(1,p.target.clamp(max=511)[:,None]).flatten()-(p.rise[0]*p.t.softmax(1)).sum(1)
    return np.stack((q,np.where(q,real-ll,0),np.where(q,real-wrong,0),100/rc-100/local,
             100/rc-100/rw,np.where(q,der.cpu().numpy(),0),100/local,100/rc),1)
def describe(scope,domain,pre,post,idx):
    count=len(idx);i=idx>=0
    # For a paired comparison, average the same query across seeds first.
    a,b=pre[idx[i]],post[i]
    x,y=a.mean(1),b.mean(1)
    use=(x[:,0]>0)&(y[:,0]>0)
    def corr(s,z):
        if len(s)<4 or np.std(s)==0 or np.std(z)==0:return ''
        return np.corrcoef(s,z)[0,1]
    def avg(x):return float(x.mean()) if x.size else ''
    cc=corr(x[use,1],y[use,1]);cr=corr(x[use,1],y[use,3])
    # Each observed label contributes conditional log gain only on seeds with it in-slate.
    def sums(A):
        count=A[:,:,0].sum()
        return [A[:,:,j].sum()/count if count else '' for j in (1,2,5)]
    return [scope,domain,count,len(a),int(use.sum()),avg(x[:,3]),avg(y[:,3]),avg(post[:,:,3]),
        *sums(a),*sums(b),*sums(post),cc,cr,avg(y[x[:,1]>0,3]),avg(y[x[:,1]<0,3])]
@torch.no_grad()
def study(horizon,cfg):
    rows=[]
    for corpus,keys in zip(['amazon','douban'],[list(cfg)[:2],list(cfg)[2:]]):
        allpairs=[]
        for test in keys:
            tag,jobs=cfg[test]
            for d,j in frames(tag,jobs):
                k=jobs[j];prior=[];latest=[]
                for s in seeds:
                    a=frozen(tag,s,d,k);b=frozen(tag,s,d,j)
                    prior.append(measures(a));latest.append(measures(b))
                before=np.stack(prior,1);after=np.stack(latest,1)
                where={u:r for r,u in enumerate(a.uid) if a.day[r]<b.cut}
                ix=np.array([where.get(u,-1) for u in b.uid])
                rows.append(describe(test+str(j),d,before,after,ix))
                allpairs.append((before,after,ix))
        labels=np.concatenate([a[x] for a,b,x in allpairs]);after=np.concatenate([b for a,b,x in allpairs])
        ix=np.where(np.concatenate([x>=0 for a,b,x in allpairs]),np.arange(len(after)),-1)
        rows.append(describe(horizon,corpus,labels,after,ix))
        print(rows[-1],flush=True)
    return rows
if __name__=='__main__':
    rows=study('45d',old)+study('21d',new)
    with (home/'time_audit.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('scope domain n paired in_both_any_seed dmrr_first dmrr_next dmrr_next_all first_log first_vs_shuffled first_derivative next_log next_vs_shuffled next_derivative next_all_log next_all_vs_shuffled next_all_derivative corr_log_log corr_log_mrr next_if_past_positive next_if_past_negative'.split())
        w.writerows(rows)
