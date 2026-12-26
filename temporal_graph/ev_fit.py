"""Ablate local personalization, outside-domain information and evidence allocation.
Training pools domain loss derivatives. No raw candidate scores are sent to a server.
"""
import sys,time,json,hashlib
import numpy as np
import torch
from types import SimpleNamespace as NS
from pathlib import Path
from ev_signals import file,home,panel,seeds,domains
import rel_model as rm
from rel_model import rank,gpu,fit
tests={tag:(tag,js) for tag,(_,_,js) in rm.folds.items()}
tests.update({'ar17':('a17',[52,53]),'dr16':('d16',[30,31]),'dr17':('d17',[32])})
def frames(tag,jj):
    for j in jj:
        for d in domains[rm.folds[tag][0]]:
            if d!='Movie' or j not in (10,11):yield d,j
def read(tag,s,d,j,train):
    t=rm.folds[tag][0]
    with np.load(panel(t,d,j,s)) as a,np.load(file(t,d,j,s)) as b:
        assert np.array_equal(a['uid'],b['uid'])
        cut=int(a['cut']);use=a['rank']<=512 if train else slice(None)
        z=NS(**{k:a[k][use] for k in ('ctx','rank','uid','day','pop','trend','recent','score','agree','wrong','peer')})
        v={k:gpu(b[k][use].astype('f')) for k in b if k!='uid'}
    coef=json.loads((rm.pool.home/'model'/t/str(s)/'fit0.json').read_text())
    w=np.asarray(coef['local']['coef']).reshape(4,3)
    a,b,c=w[0]+w[1+domains[t].index(d)]
    base=(1+a)*z.score.astype(float)+b*z.pop+c*z.trend
    p=NS(target=gpu(z.rank-1).long(),uid=z.uid,cut=cut,day=z.day,active=z.ctx[:,5]>0,domain=d,j=j,
         x=gpu(rm.covariates(z)),base=gpu(base.astype('f')),r=gpu((z.recent-z.recent.mean(1,keepdims=True)).astype('f')))
    setting=json.loads(rm.setting(tag,s).read_text())
    if not train:assert setting['through']<cut
    rm.prepare(p,setting)
    p.loc=v['local']
    p.age=3*(gpu(z.ctx[:,0])-np.log(91.)).clamp(-4,4)
    p.cases=[]
    for prefix,old in [('real',z.peer),('swap',z.wrong)]:
        raw=v[prefix+'_raw'];check=v[prefix+'_check'];obs=v[prefix+'_x']
        conf,agreement,mass=obs.T
        # Receiver-side agreement relative to peers in the same source message,
        # recent need and head concentration are computed before accessing the label.
        top=p.anchor.topk(10,dim=1)
        margin=top.values[:,0]-top.values[:,9]
        X=torch.stack([torch.ones_like(mass),2*p.rel-1,p.x[:,1],p.x[:,2],
           p.x[:,8],margin-1,2*conf-1,4*mass-1,5*agreement,
           raw.gather(1,top.indices).mean(1)-raw.mean(1)],1).clamp(-2,2)
        p.cases.append(NS(raw=raw,check=check,feat=X,old=torch.asinh(10*gpu(old)),live=conf>0))
    if train:
        for obj in [p,*p.cases]:
            for k,x in vars(obj).items():
                if torch.is_tensor(x) and x.is_floating_point():setattr(obj,k,x.double())
    return p
def model(p,w,k,swap=False,index=None,drop=None):
    b=p.cases[int(swap)]
    if k=='local_knn':return p.anchor+w[0]*p.loc
    if k=='legacy':return p.anchor+w[0]*b.old
    coeff=1
    if k=='clock':coeff=p.age.sigmoid()
    if k in ('adaptive','null_fit'):
        coeff=(p.age*.5+b.feat@w[2:]).sigmoid()
        if index is not None:coeff=coeff[index]
    if torch.is_tensor(coeff):coeff=coeff[:,None]
    if k=='raw':return p.strong+w[0]*b.raw
    if k=='check':return p.strong+w[0]*b.check
    residual=w[0]*b.raw*(drop!='raw')+w[1]*b.check*(drop!='check')
    return p.strong+coeff*residual
def cfg(tag,s):return home/'models'/tag/f'{s}.json'
def train(tag,s):
    f=cfg(tag,s)
    if f.exists():return
    t,js,_=rm.folds[tag]
    start=time.time();torch.cuda.reset_peak_memory_stats()
    panels=[read(tag,s,d,j,True) for d,j in frames(tag,js)]
    obj={'through':max(int(p.day.max()) for p in panels),'n':sum(len(p.uid) for p in panels)}
    for k in ['local_knn','legacy','raw','check','both','clock','adaptive','null_fit']:
        nch=2 if k in ('both','clock','adaptive','null_fit') else 1
        extra=10 if k in ('adaptive','null_fit') else 0
        reg=[16.]*nch+[6.]*extra
        def objective(p,w):
            return model(p,w,k,k=='null_fit')
        obj[k]=fit(panels,objective,[.12]*nch+[0.]*extra,np.asarray(reg),
                       [(0.,3.)]*nch+[(-3.,3.)]*extra)
        if k=='local_knn':
            for p in panels:p.strong=p.anchor+obj[k]['coef'][0]*p.loc
    obj.update(seconds=time.time()-start,peakMB=torch.cuda.max_memory_allocated()/1e6)
    f.parent.mkdir(exist_ok=True,parents=True);f.write_text(json.dumps(obj,indent=1))
    print(tag,s,obj['n'],round(obj['seconds'],2),[round(obj[k]['coef'][0],3) for k in ('local_knn','legacy','raw','check','both','adaptive')],flush=True)
def permutation(p,g):
    # Preserve the complete allocation distribution separately within a domain, time and exposure status.
    ix=np.arange(len(p.uid));live=p.cases[0].live.cpu().numpy()
    for active in [False,True]:
        ii=np.flatnonzero(live==active);ix[ii]=g.permutation(ii)
    return gpu(ix).long()
def path(test,s,d,j,sub='pred'):return home/sub/test/str(s)/f'{d}{j}.npz'
@torch.no_grad()
def predict(test,s):
    tag,js=tests[test];tag='a18' if tag=='return' else tag
    config=json.loads(cfg(tag,s).read_text())
    weights={k:gpu(np.asarray(v['coef'],'f')) for k,v in config.items() if isinstance(v,dict)}
    for d,j in frames(tag,js):
        out=path(test,s,d,j)
        if out.exists():continue
        p=read(tag,s,d,j,False);assert config['through']<p.cut
        res={'uid':p.uid,'active':p.active,'local':rank(p,p.anchor)}
        p.strong=model(p,weights['local_knn'],'local_knn')
        for k,w in weights.items():
            res[k]=rank(p,model(p,w,k,k=='null_fit'))
        for k in ['raw','check','both','clock','adaptive']:
            res[k+'_swap']=rank(p,model(p,weights[k],k,True))
        for k in ['raw','check']:
            res['drop_'+k]=rank(p,model(p,weights['adaptive'],'adaptive',drop=k))
        gen=np.random.default_rng(28481+j+s)
        # Save only per-query ranks, averaging controls in metric space in the report.
        res['permutations']=np.stack([rank(p,model(p,weights['adaptive'],'adaptive',index=permutation(p,gen))) for rep in range(32)])
        if test in rm.folds:
            with np.load(rm.run/'pred'/test/str(s)/out.name) as a,np.load(rm.run/'extra'/test/str(s)/out.name) as b:
                assert np.array_equal(res['uid'],a['uid']) and np.array_equal(res['local'],a['local'])
                res['historical']=b['safe']
        out.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(out,**res)
    print('evaluated',test,s,flush=True)
if __name__=='__main__':
    for test in sys.argv[1:] or list(rm.folds):
        tag=tests[test][0]
        for s in seeds:
            train('a18' if tag=='return' else tag,s)
            predict(test,s)
