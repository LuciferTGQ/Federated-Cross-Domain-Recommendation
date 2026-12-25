"""Forecast source value separately for admission and order; no changes to the encoder."""
from credit_data import *
from scipy.special import expit,logsumexp
import csv
K=10
out=root/'paired'
def write(folder,name,columns,rows):
    with (folder/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(columns.split());w.writerows(rows)
def local_top(scores,items):
    return np.lexsort((items,-scores),axis=1)[:,:K]
def rank(z,col,y):
    row=np.arange(len(y))
    a=z[row,y,None]
    return 1+((z>a)|((z==a)&(col<col[row,y,None]))).sum(1)
def deploy(p,a,b):
    # A total order: select 10 by z+a, sort those by z+b, and preserve local order outside.
    # Count competitors at the label rather than sorting a full list for each intervention.
    top=local_top(p.z+a,p.col)
    admitted=np.zeros_like(p.z,dtype=bool)
    np.put_along_axis(admitted,top,True,axis=1)
    z=np.where(admitted,p.z+b,p.z)
    row=np.arange(len(z))
    ref=z[row,p.y,None]
    same=(z>ref)|((z==ref)&(p.col<p.col[row,p.y,None]))
    first=admitted[row,p.y,None]
    win=(admitted&~first)|((admitted==first)&same)
    pos=p.base.copy();pos[p.ix]=1+win.sum(1)
    return pos
def gains(p,historical):
    # The first two objectives measure changes in inclusion probability and conditional
    # top-10 log likelihood. Log probability over all 128 is the shared-objective control.
    use=p.prior[p.ix] if historical else np.ones(len(p.ix),bool)
    z=p.z[use];c=p.col[use];y=p.y[use];a=p.A[use]
    row=np.arange(len(y));idx=local_top(z,c)
    sort=-np.sort(-z,axis=1)
    temperature=np.maximum((sort[:,4]-sort[:,19])*.5,1.e-4)
    valid=(idx==y[:,None]).any(1)
    def utility(v):
        value=v[row,y]
        tmp=v.copy();tmp[row,y]=-np.inf
        threshold=np.partition(tmp,-K,axis=1)[:,-K]
        inside=expit((value-threshold)/temperature)
        top_ll=np.where(valid,value-logsumexp(np.take_along_axis(v,idx,1),axis=1),0.)
        ll=value-logsumexp(v,axis=1)
        hr=(value>threshold).astype(float)
        rr=1/rank(np.take_along_axis(v,idx,1),np.take_along_axis(c,idx,1),np.argmax(idx==y[:,None],1))
        return np.stack((inside,top_ll,ll,hr,rr*valid),axis=1)
    empty=utility(z);both=utility(z+a.sum(2))
    diff=utility(z+a[:,:,0])-utility(z+a[:,:,1])
    vals=np.stack((both-empty+diff,both-empty-diff),2)*.5
    # Absent sources contribute zero by construction.
    vals*=p.active[use,None,:]
    return vals
def strength(u):
    signal=u.sum(0)
    scale=np.sqrt((u*u).sum(0))
    credit=signal.clip(min=0)
    return credit/(credit+scale+1.e-10)
def policies(p,earlier,latest):
    out={'local':p.base}
    zero=np.zeros_like(p.z)
    def full(a):
        r=p.base.copy();r[p.ix]=rank(p.z+a,p.col,p.y)
        return r
    msg=p.A.sum(2)
    out['long']=full(msg)
    out['long10']=deploy(p,msg,msg)
    out['order']=deploy(p,zero,msg)
    out['admit']=deploy(p,msg,zero)
    out['swap']=full(p.B.sum(2))
    for name,u in [('static',earlier),('recent',latest),('cumulative',np.concatenate([earlier,latest]))]:
        if latest is earlier and name=='cumulative':continue
        h=strength(u)
        a,b,g=p.A@h[0],p.A@h[1],p.A@h[2]
        out[name+'_split']=deploy(p,a,b)
        out[name+'_shared']=deploy(p,g,g)
        if name!='recent':continue
        out['recent_order']=deploy(p,zero,b)
        out['recent_admit']=deploy(p,a,zero)
        out['recent_reverse']=deploy(p,b,a)
        out['recent_swap']=deploy(p,p.B@h[0],p.B@h[1])
        out['recent_equal']=deploy(p,msg*h[0].mean(),msg*h[1].mean())
        out['recent_crossed']=deploy(p,p.A@h[0,::-1],p.A@h[1,::-1])
    if latest is earlier:out['cumulative_split']=out['static_split'];out['cumulative_shared']=out['static_shared']
    return out
def run():
    out.mkdir(exist_ok=True,parents=True);records=[]
    for t in clients:
        for d in clients[t]:
            for s in runs(t):
                past=get(t,d,s,3);earlier=gains(past,True)
                for j in [4,5]:
                    p=get(t,d,s,j)
                    assert np.array_equal(past.names,p.names)
                    latest=earlier if j==4 else gains(past,True)
                    pred=policies(p,earlier,latest)
                    path=out/f'{t}_{d}_{s}_{j}.npz'
                    if not path.exists():np.savez(path,**pred)
                    # Subsequent comparisons are diagnostics only; they never feed prediction.
                    after=gains(p,False);w=strength(latest)
                    for k,src in enumerate(p.names):
                        for m,key in enumerate(['admission','order','shared','hit','reciprocal']):
                            a=latest[:,m,k];b=after[:,m,k]
                            records.append([t,j,d,src,s,key,len(a),len(b),a.sum(),np.linalg.norm(a),w[m,k],b.sum(),np.linalg.norm(b)])
                    print(t,d,s,j,'#hist',len(latest),'weights',w[:2].round(2).tolist(),flush=True)
                    past=p
    write(out,'directions_all','data period target source seed utility history_n evaluation_n signal l2 weight realized realized_l2',records)
if __name__=='__main__':run()
