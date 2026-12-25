"""Only 2016 profiles and held targets fit the two source-specific gate intercepts
and the shared quality coefficients. 2017/2018 ranks use that frozen function.
"""
from renew_history import *
from renew_confirm import decision
from renew_balance import place,group
from cover_risk import train,apply
from types import SimpleNamespace
from sparse_summary import metrics
import json
dest=root/'rank'
def context(year,d,variant,channel='votes'):
    z=load(year,d);n=int(z['n'])
    p=dest/str(year)/d
    with np.load(p/'local.npz') as f:a=dict(f)
    q=a['q'];u=z['row'][q]
    gap=z['cut']-z['day'][z['offset'][u+1]-1]
    cols=a['col'];features=[];act=[];m=[];mean=[];rec=[]
    src=[]
    for k in [0,1]:
        with np.load(root/channel/str(year)/d/f'{k}_{variant}.npz') as v:
            assert np.array_equal(v['q'],q)
            src.append(str(v['source']))
            W=sp.csr_matrix((v['values'],v['index'],v['offset']),shape=(len(q),n))
            mass=v['confidence'];prior=v['pi']
            obs=np.asarray(W[np.repeat(np.arange(len(q)),128),cols.ravel()]).reshape(cols.shape)
            bg=mass[:,None]*prior[cols]
            m.append(obs-np.log1p(bg/(.001+bg)))
            act.append(v['active'])
            mean.append(v['agree']);rec.append(v['agree']+v['change'])
            features.append(np.column_stack([mass-.5,np.log1p(v['eff'])/2-1,
                np.tanh(2*v['agree']),np.tanh(2*v['change']),.5-np.exp2(-gap/180.)]))
    x=np.concatenate((np.broadcast_to(np.eye(2),(len(q),2,2)),np.stack(features,1)),2)
    # 'local' is [dummy, full] internally. No use of a sampled candidate panel.
    local=np.stack([a['local'][0]]*2)
    v=SimpleNamespace(col=cols,local=local,sample=None,x=x,active=np.stack(act,1),scores=a['scores'],
                 label=a['label'],orig=np.stack(m,2),agree=np.stack(mean,1),recent=np.stack(rec,1),
                 share=a['share'],days=a['days'],src=src)
    return v
def run(d,channel='votes'):
    suffix='' if channel=='votes' else '_'+channel
    file=dest/(d+suffix+'_gate.json')
    if file.is_file():cfg=json.loads(file.read_text())
    else:
        cal=context(2016,d,'real',channel)
        cfg=dict(source=cal.src,gate=train(cal,'orig',True,False),fixed=train(cal,'orig',False,False))
        file.write_text(json.dumps(cfg,indent=1))
    for year in (2017,2018):
        path=dest/str(year)/d/('transfer'+suffix+'.npz')
        if path.exists():continue
        v=context(year,d,'real',channel);w=context(year,d,'swap',channel)
        assert v.src==w.src==cfg['source']
        def msg(p):
            g=apply(p,cfg['gate'])[1]
            return p.orig*g[:,None,:]
        M=msg(v);N=msg(w)
        obs,approve=decision(v,M,v.agree,v.recent,N,w.agree,w.recent)
        obs['fixed']=place(v,apply(v,cfg['fixed'])[0])
        for i,s in enumerate(cfg['source']):obs['from_'+s]=place(v,M[:,:,i])
        noise=np.random.default_rng(7727).random(len(v.share))
        obs['preserve']=place(v,M.sum(2),group(v.share[v.col],noise[v.col]))
        obs['random_slot']=place(v,M.sum(2),group(noise[v.col],v.col))
        assert np.array_equal(place(v,np.zeros_like(v.scores))[1],v.local[1])
        np.savez(path,**{k:x[1] for k,x in obs.items()},active=v.active,confirmed=approve,gate=apply(v,cfg['gate'])[1])
        print(d,year,{k:metrics(x[1]).mean(0).round(5).tolist() for k,x in obs.items() if k in ('local','long','swap','confirm','admit_confirm')},flush=True)
if __name__=='__main__':
    for d in sys.argv[1:] or domains:
        for channel in ['votes','fresh']:run(d,channel)
