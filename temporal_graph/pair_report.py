"""Paired daily Douban results. Bootstrap once per distinct account, after averaging seeds."""
import json,csv
from pathlib import Path
from sparse_summary import seeds,metrics
import numpy as np
root=Path('private/temporal_graph')
folder=root/'pairing'
dest=Path('temporal_graph/pairing');dest.mkdir(exist_ok=True)
domains=['Book','Movie','Music']
def summary(modes):
    curves={};scores={};table=[]
    for method in modes:
        curves[method]=[]
        for seed in seeds:
            sub=folder/f'eval_{method}_{seed}'
            rec=json.loads((sub/'metrics.json').read_text())
            curves[method].append(rec)
            for filename in ('test.npz','direction.npz'):
                if not (sub/filename).exists():continue
                with np.load(sub/filename) as data:
                    for key in data:
                        d,view=key.split('_',1)
                        k='stats' if view=='prior' else method if view=='raw' else method+'_'+view
                        scores.setdefault(k,{}).setdefault(d,{})[seed]=data[key]
    replay=folder/'replay_cuda'
    checks={}
    for ref in ['FedDCSR','FairFRL','LocalDCSR']:
        check=replay/(ref+'_replay.json')
        if not check.exists():continue
        checks[ref]=json.loads(check.read_text())
        for seed in seeds:
            with np.load(replay/(ref+str(seed)+'.npz')) as data:
                for d in domains:
                    scores.setdefault(ref,{}).setdefault(d,{})[seed]=data[d]
            matched=replay/(ref+str(seed)+'_dir.npz')
            if matched.exists():
                with np.load(matched) as data:
                    for name in data:
                        d,view=name.split('_')
                        tag='directionOnly' if view=='prior' else ref+'_'+view
                        scores.setdefault(tag,{}).setdefault(d,{})[seed]=data[name]
    groups=[];users=[]
    for d in domains:
        p=root/'flow'/f'{d}4'
        users.append(np.load(p/'panel.npz')['uid'])
        groups.append((np.load(p/'message.npz')['length']>0).any(1))
    allids=np.unique(np.concatenate(users))
    ids=[np.searchsorted(allids,u) for u in users]
    values={};report={}
    for k,v in scores.items():
        a=[metrics(np.stack([v[d][s] for s in seeds])) for d in domains]
        vals=np.stack([x.mean(2) for x in a])
        values[k]=[x.mean(0) for x in a]
        macro=vals.mean(0)
        for d,dv in zip(domains+['macro'],[*vals,macro]):
            for seed,row in zip(seeds,dv):table.append([d,k,seed,*row.ravel().tolist()])
        by={}
        for tag in ['overlap','onlyLocal']:
            by[tag]=np.mean([x[:,:,mask if tag=='overlap' else ~mask].mean(2) for x,mask in zip(a,groups)],(0,1)).tolist()
        report[k]=dict(mean=macro.mean(0).tolist(),seed=macro.tolist(),domains=vals.mean(1).tolist(),**by)
    for k in modes:
        report[k]['validation']=[float(np.mean(t['history'][t['best']-1],0)[0]) for t in curves[k]]
        report[k]['weight']=[t['alpha'] for t in curves[k]]
    candidates=[
        ('recent_fed_direction','FedDCSR_direction'),('recent_fed_direction','FairFRL_direction'),
        ('recent_fed_direction','FedDCSR_common'),('recent_fed_direction','FairFRL_common'),
        ('recent_fed_direction','directionOnly'),('FedDCSR_direction','LocalDCSR_direction'),
        ('recent_fed','FedDCSR'),('recent_fed','FairFRL'),('FedDCSR','LocalDCSR'),
        ('stream','FedDCSR'),('recent_fed_direction','FedDCSR'),('stream_direction','FedDCSR'),
        ('recent_fed_direction','FairFRL'),('user_fed','stream'),('mean_fed','user_fed'),('recent_fed','stream'),
        ('recent_fed','user_fed'),('recent_fed','mean_fed'),('recent_fed','recent_silent'),
        ('recent_fed','recent_filters'),('recent_fed','recent_permute'),('recent_filters','recent_silent'),
        ('recent_fed_direction','recent_permute_direction'),('recent_fed_direction','recent_filters_direction'),
        ('recent_filters_direction','recent_silent_direction'),('recent_permute_direction','recent_silent_direction'),
        ('recent_fed_direction','stream_direction'),('recent_fed_direction','recent_silent_direction'),
        ('recent_fed_common','stream_common'),('recent_fed_common','recent_silent_common'),
        ('recent_fed_direction','mean_fed_direction'),('recent_fed_direction','table_fed_direction'),
        ('recent_fed_direction','user_fed_direction'),('recent_fed_direction','stats'),
        ('recent_fed','table_fed'),('recent_silent','noComm'),('stream','noComm'),
        ('recent_fed','recent_fed_cut'),('user_fed','user_fed_cut'),
        ('recent_fed','recent_fed_drop_hi'),('recent_fed','recent_fed_drop_lo'),
        ('recent_fed','recent_fed_drop_even'),('recent_fed','recent_fed_drop_backward'),
        ('recent_fed_mixed','stream_mixed'),('recent_fed_mixed','recent_silent_mixed'),
        ('recent_fed_mixed','stats'),('stream_mixed','stats'),('recent_fed','stats')]
    pairs=[(a,b) for a,b in candidates if a in report and b in report]
    contrasts={}
    for a,b in pairs:
        dl=np.array(report[a]['seed'])-np.array(report[b]['seed'])
        contrasts[a+'-'+b]=dict(diff=dl.mean(0).tolist(),mrrBySeed=dl[:,:,0].T.tolist())
    # Earlier baselines saved sampled ranks only. Do not invent full-catalog metrics.
    historical={}
    for name in ['FedDCSR','FairFRL','FedContrastVAE','LocalDCSR']:
        arr=[]
        for j,d in enumerate(domains):
            ranks=[]
            for seed in seeds:
                model=name+('' if seed==42 else '-'+str(seed))
                ranks.append(np.load(Path('private/daily',model,'src',d+'-test.npy')).ravel())
            a=metrics(np.stack(ranks))
            assert a.shape[1]==len(users[j])
            arr.append(a)
        am=np.stack([r.mean(1) for r in arr])
        diff=[values['recent_fed'][i][0]-r.mean(0) for i,r in enumerate(arr)]
        historical[name]=dict(mean=am.mean((0,1)).tolist(),domains=am.mean(1).tolist(),
            sampleDifference=np.mean([m.mean(0) for m in diff],0).tolist())
        counts=np.zeros((len(allids),len(domains)));effect=np.zeros_like(counts)
        for j,index in enumerate(ids):
            counts[index,j]=1
            effect[index,j]=diff[j][:,0]
        boot=[];rng=np.random.default_rng(7711)
        for _ in range(40):
            sampled=rng.integers(len(allids),size=(50,len(allids)))
            boot.extend((effect[sampled].sum(1)/counts[sampled].sum(1)).mean(1))
        historical[name]['recentMinusRefMRR95']=np.percentile(boot,[2.5,97.5]).tolist()
    rng=np.random.default_rng(7711)
    delta=[np.stack([(values[a][j]-values[b][j])[:,:,0].T for a,b in pairs],1).reshape(len(idj),-1) for j,idj in enumerate(ids)]
    draws=[]
    for _ in range(40):
        sampled=rng.integers(len(allids),size=(50,len(allids)))
        count=np.bincount((sampled+np.arange(50)[:,None]*len(allids)).ravel(),minlength=50*len(allids)).reshape(50,-1)
        draws.append(np.mean([count[:,ix]@x/count[:,ix].sum(1,keepdims=True) for x,ix in zip(delta,ids)],0))
    ci=np.percentile(np.concatenate(draws).reshape(2000,len(pairs),2),[2.5,97.5],axis=0)
    for j,(a,b) in enumerate(pairs):contrasts[a+'-'+b]['mrrCI']=ci[:,j].T.tolist()
    meta=dict(seeds=seeds,domains=domains,nUsers=len(allids),queries=list(map(len,users)),overlap=[int(x.sum()) for x in groups])
    (dest/'summary.json').write_text(json.dumps(dict(meta=meta,methods=report,contrasts=contrasts,sampledOnly=historical,replay=checks),indent=1))
    (dest/'validation.json').write_text(json.dumps(curves,indent=1))
    with (dest/'results.csv').open('w',newline='') as f:
        csv.writer(f).writerows([['domain','method','seed','sampleMRR','sampleHR10','sampleNDCG10','fullMRR','fullHR10','fullNDCG10']]+table)
    for k in ['stats',*modes]:
        print(k,np.array(report[k]['mean']).flatten().round(4),report[k].get('weight'))
if __name__=='__main__':
    import sys
    summary(sys.argv[1:])
