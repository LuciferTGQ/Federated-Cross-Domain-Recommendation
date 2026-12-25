"""Conservative updates. Full transfer is the prior on admission and lower ranks.
Let prior observed errors attenuate each source independently; promotion to first
requires posterior evidence from resolved historical contests.
"""
from credit_guard import *
from scipy.special import betainc
policy=root/'policy'
def rule(v):
    gain=gains(v,True)
    a,b=np.minimum(1,2*smooth(gain)[:2])
    use=v.prior[v.ix]
    before=rank(v.z[use],v.col[use],v.y[use])
    after=rank(v.z[use]+v.A[use].sum(2),v.col[use],v.y[use])
    wins=int(((before!=1)&(after==1)).sum())
    losses=int(((before==1)&(after!=1)).sum())
    prob=1-betainc(wins+1,losses+1,.5)
    return a,b,prob,wins,losses
def locked(p,a,b,protect=True):
    if protect:
        b=b.copy()
        winner=local_top(p.z,p.col)[:,0]
        b[np.arange(len(winner)),winner]+=1+np.ptp(p.z+b,axis=1)
    return deploy(p,a,b)
def evaluate(p,latest,initial):
    ans={}
    def trial(name,coeff,source=p.A,free=False):
        a,b,prob,*_=coeff
        ans[name]=locked(p,source@a,source@b,not free and prob<.95)
    trial('conditional',latest)
    trial('conditional_swap',latest,p.B)
    trial('conditional_static',initial)
    trial('conditional_free',latest,free=True)
    a,b,prob,*_=latest
    trial('conditional_reversed',(a[::-1],b[::-1],prob))
    trial('conditional_equal',(np.repeat(a.mean(),2),np.repeat(b.mean(),2),prob))
    trial('conditional_shared',(np.sqrt(a*b),np.sqrt(a*b),prob))
    trial('conditional_lock',(a,b,0.))
    x=p.A.sum(2);y=p.B.sum(2)
    ans['lock_swap']=locked(p,y,y)
    ans['admit_swap']=deploy(p,y,0.)
    ans['lock_order']=locked(p,np.zeros_like(x),x)
    ans['just_champion_test']=locked(p,x,x,prob<.95)
    return ans
def main():
    policy.mkdir(parents=True,exist_ok=True)
    records=[]
    for t in clients:
        for s in runs(t):
            for d in clients[t]:
                first=rule(get(t,d,s,3))
                for j in (4,5):
                    v=get(t,d,s,j);current=first if j==4 else rule(get(t,d,s,j-1))
                    a,b,prob,w,l=current
                    records.append([t,j,d,s,*a,*b,w,l,prob,int(prob>=.95)])
                    ans=evaluate(v,current,first)
                    file=policy/f'{t}_{d}_{s}_{j}.npz'
                    if not file.exists():np.savez(file,**ans)
    write(policy,'thresholds','data period target seed a0 a1 b0 b1 won lost posterior may_replace_first',records)
if __name__=='__main__':main()
