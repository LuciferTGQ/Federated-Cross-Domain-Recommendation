"""Does protected transfer add to the stronger quarter-calibrated local model?
Retain the original local top-128 set. The prior policies are frozen.
"""
from types import SimpleNamespace as NS
from pathlib import Path
from collections import defaultdict
import sys,json,gc
import numpy as np
from scipy.special import expit
import rank_peer as peer,rank_data as rd,rank_path as rp
from rank_experiment import legacy,home as prior
from rank_joint import home,domains,seeds
from rank_joint_table import compare
from credit_model import write
from trust_confirm import logits

cases=[('amazon','2017',[42,43]),('amazon','2018',[6,7]),('douban','2016',[6,7]),('douban','extra',[8])]
store=home/'head'
def cal(t,d,s,p,pop,trend):
    cfg=json.loads((home/'model'/t/str(s)/'fit0.json').read_text())
    weights=np.array(cfg['local']['coef']).reshape(4,3)
    score,a,b=weights[0]+weights[domains[t].index(d)+1]
    heat=a*pop[p.col];moment=b*trend[p.col]
    def reorder(z):
        order=np.lexsort((p.col,-z),1)
        pos=np.empty_like(order)
        np.put_along_axis(pos,order,np.arange(128)[None,:],axis=1)
        y=np.where(p.y>=0,pos[np.arange(len(p.y)),p.y.clip(min=0)],-1)
        base=np.where(y>=0,y+1,p.base)
        return order,y,base
    z=p.z*(1.+score)+heat+moment
    ix,y,base=reorder(z)
    local=NS(z=rp.matrix(z,ix),col=rp.matrix(p.col,ix),y=y,base=base,
             uid=p.uid,ctx=p.ctx,gate=p.gate,feature=p.feature,A=p.A[np.arange(len(ix))[:,None],ix])
    r=dict(base=p.base,local=base,no_trend=reorder(z-moment)[2],trend_only=reorder(p.z+moment)[2])
    return local,ix,r

def apply(t,d,j,s,v,cost):
    mark=4 if j>=40 else 5
    fit=json.loads((prior/t/str(s)/f'fit_{mark}.json').read_text())['personal']
    origin=json.loads((rd.tr.old/f'{t}_{d}_{s}_{mark}.json').read_text())
    active=v.ctx[:,2]>0
    E=rp.construct(v)
    risk=peer.uncertainty(E,cost)
    L=logits(t,v,'prefix',origin['models']['prefix'])
    factor=(v.gate*expit(-L)).sum(1)/v.gate.sum(1).clip(min=1.e-10)
    logit=rp.predict(E,fit)
    ref=legacy(v,t,d,s,j)[0]
    def protect(f):
        pred=np.minimum(E.dm+E.dz-f*risk,logit)
        return np.where(active,rp.policy(v,E,np.tanh(.5*pred))[0],ref)
    return dict(long=rp.original(v,E),guard=protect(1.),soft=protect(factor[E.row]),
                direct=np.where(active,rp.policy(v,E,np.tanh(.5*logit))[0],ref),mute=np.where(active,v.base,ref))

def experiment(t,d,j):
    path=store/t/f'{d}{j}.npz'
    if path.exists():return
    path.parent.mkdir(exist_ok=True,parents=True)
    if j==8:
        for s in seeds:
            f=rd.root/'local'/t/f'{d}_{s}_{j}.npz'
            if not f.exists():
                with np.load(rd.root/'wide'/t/f.name) as src:slate=dict(src)
                for key in ('col','z'):slate[key]=slate[key][:,:128]
                slate['y']=np.where(slate['y']<128,slate['y'],-1)
                np.savez(f,**slate)
        rd.pack(t,d,j)
    z=rd.data(t,d,j)
    def freq(half):
        return np.bincount(z['item'],weights=np.exp2((z['day']-z['cut'])/half),minlength=int(z['n']))
    pop=np.log1p(freq(365.));trend=np.log1p(freq(90.))-pop
    obs=[rd.read(t,d,s,j) for s in seeds]
    penalties=[peer.compute(t,d,j,obs,w) for w in [False,True]]
    ranks=defaultdict(list)
    for h,(s,p) in enumerate(zip(seeds,obs)):
        v,order,r=cal(t,d,s,p,pop,trend)
        for w in [0,1]:
            if w:
                v=NS(**{**vars(v),'A':p.wA[np.arange(len(order))[:,None],order],
                        'gate':p.wgate,'feature':p.wfeature})
            cost=rp.matrix(penalties[w][h],order)
            values=apply(t,d,j,s,v,cost)
            for a,x in values.items():r[('wrong_' if w else '')+a]=x
        for k,x in r.items():ranks[k].append(x)
    if j==8:
        with np.load(rd.root/'input'/t/f'{d}_42_7.npz') as f:prev=f['uid']
    else:
        past={42:41,43:42,6:5,7:6}[j]
        with np.load(prior/t/'42'/f'{d}{past}_meta.npz') as f:prev=f['uid'][f['target']<int(z['cut'])]
    np.savez(path,uid=p.uid,active=p.ctx[:,2],back=np.isin(p.uid,prev),**ranks)
    print('head',t,j,d,len(p.uid),flush=True)
def main():
    tab=defaultdict(list)
    for t,name,js in cases:
        allpanels=[]
        for j in js:
            batch=[]
            for d in domains[t]:
                experiment(t,d,j);gc.collect()
                with np.load(store/t/f'{d}{j}.npz') as f:r=dict(f)
                bundle=r.pop('uid'),r.pop('active'),r.pop('back'),r
                batch.append(bundle)
                compare(t,j,d,0,[bundle],tab,False)
            compare(t,j,'micro',0,batch,tab,False)
            allpanels.extend(batch)
        for arm in ['soft','guard','local']:
            ref=['base','no_trend','trend_only'] if arm=='local' else ['base','local','long','direct','mute','wrong_'+arm]
            compare(t,name,'micro',0,allpanels,tab,True,arm,ref,arm=='soft')
    out=home/'report'
    out.mkdir(exist_ok=True)
    cols='data period domain fixed group n'
    write(out,'head',cols+' arm MRR HR10 NDCG10 HR256',tab['joint'])
    write(out,'head_pairs',cols+' accounts arm reference metric delta low high seed42 seed2026 seed2027',tab['joint_pairs'])
if __name__=='__main__':main()
