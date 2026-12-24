"""Merge all completed runs without filtering by outcome. Equal domain macro, account cluster intervals."""
from pathlib import Path
import csv,json,sys,re
import numpy as np
from sparse_summary import metrics,seeds
base=Path('private/temporal_graph/flow')
wide=Path('private/expanded-encoder')
export=Path('temporal_graph/flow')
def wide_load(d):
    f=np.load(wide/'runs'/(d+'_test.npz'))
    u=f['u'];o=f['sources']>0
    result={}
    logs={}
    for k in f.files:
        if k in ['u','sources']:continue
        m=re.fullmatch('([a-zA-Z]+)([0-9]+)(_.*)?',k)
        if m:
            mode,s,iv=m.groups()
            result.setdefault(mode+(iv or ''),{})[int(s)]=f[k]
            if not iv:
                logs[k]=json.loads((wide/'runs'/k/'valid.json').read_text())
        else:result['stats_'+k]={s:f[k] for s in seeds}
    days=json.loads(Path('private/amazon-expanded',d,'test_days.json').read_text())
    return u,o,np.array([q[-1]-17167 for q in days]),result,logs
def douban_load(d):
    panel=base/(d+'4')
    u=np.load(panel/'panel.npz')['uid']
    o=(np.load(panel/'message.npz')['length']>0).any(1)
    times=np.asarray([q[-1]-16436 for q in json.loads(Path('private/douban-seq',d,'test_days.json').read_text())])
    files=sorted((base/d).glob('*/done.json'))
    runs={};log={}
    for f in files:
        info=json.loads(f.read_text());m=info['method'];seed=info['seed']
        log[f.parent.name]=info
        for r in sorted(f.parent.glob('*.npy')):
            name=m if r.stem=='real' else m+'_'+r.stem
            runs.setdefault(name,{})[seed]=np.load(r)
    for k,r in np.load(base/d/'stats4.npz').items():
        runs['stats_'+k]={s:r for s in seeds}
    old=np.load(Path('private/temporal_graph/route')/f'{d}_16436_catalog.npz')
    assert np.array_equal(old['u'],u)
    for method,k in [('oldLocal','local'),('oldProfile','profile0')]:
        runs[method]={s:old[k][:,j] for j,s in enumerate(seeds)}
    return u,o,times,runs,log
def summarize(big=False):
    if big:
        domains=['CDs_and_Vinyl','Books','Movies_and_TV'];name='expanded';load=wide_load
    else:
        domains=['Book','Movie','Music'];name='douban';load=douban_load
    data=[load(d) for d in domains]
    bank=Path('private/sequence-neighbors')
    for d,(_,_,_,methods,logs) in zip(domains,data):
        for suffix,prefix in [('_test.npz','affinity_'),('_rates.npz','rate_'),('_isolate.npz','iso_'),('_shrink.npz','shrink_')]:
            filename=bank/(d+suffix)
            if not filename.exists():continue
            with np.load(filename) as file:
                for key,r in file.items():
                    m=re.fullmatch('([a-zA-Z]+)([0-9]+)(_.*)?',key)
                    if m:
                        mode,seed,suf=m.groups()
                        methods.setdefault(mode+(suf or ''),{})[int(seed)]=r
                        if not suf:logs[key]=json.loads((bank/name/key/'valid.json').read_text())
                    else:methods[prefix+key]={seed:r for seed in seeds}
    ids=np.unique(np.concatenate([q[0] for q in data]))
    ix=[np.searchsorted(ids,q[0]) for q in data]
    log={d:a[4] for d,a in zip(domains,data)}
    (export/(name+'_runs.json')).write_text(json.dumps(log,indent=1))
    cases=sorted(set.intersection(*(set(q[3]) for q in data)))
    report=dict(domains=domains,queries=[len(i) for i in ix],unique=len(ids),linked=[int(q[1].sum()) for q in data])
    raw={};summary=report['methods']={};rows=[]
    for method in cases:
        common=sorted(set.intersection(*(set(q[3][method]) for q in data)))
        mm=[metrics(np.stack([q[3][method][s] for s in common])) for q in data]
        fields={}
        for group in ['all','linked','first90','later']:
            vals=[]
            for m,(u,o,t,_,_) in zip(mm,data):
                mask=dict(all=np.ones(len(u),bool),linked=o,first90=t<90,later=t>=90)[group]
                vals.append(m[:,:,mask,:].mean(2))
            a=np.stack(vals)
            if group=='all':
                for d,dom in zip(domains+['macro'],[*a,a.mean(0)]):
                    for s,r in zip(common,dom):
                        rows.append([d,method,s,*r.flatten().tolist()])
                fields['domains']=a.mean(1).tolist()
                fields['seedMetrics']=a.mean(0).tolist()
            fields[group]=a.mean((0,1)).tolist()
        raw[method]=[m.mean(0) for m in mm]
        summary[method]=dict(seeds=common,**fields)
    with (export/(name+'_results.csv')).open('w',newline='') as f:
        csv.writer(f).writerows([['domain','method','seed','sampleMRR','sampleHR10','sampleNDCG10','fullMRR','fullHR10','fullNDCG10']]+rows)
    pairs=['fedRate privateRate','pulse fedRate','pulse privateRate','pulse pulse_cut','pulse pulse_wrong','pulse mismatch','pulse pulse_noID','pulse pulse_reverse','pulse pulse_sym','fedRate fedRate_reverse','fedRate fedRate_noID','fedRate fedRate_sym','pulse stats_time','privateRate stats_time','fedRate stats_time','trunk privateRate','linked trunk','linked linkSwap','linked linked_cut','linked linked_wrong','linked stats_time','trunk stats_time','stats_time stats_direction','stats_direction stats_bag','stats_time stats_sym','trunk fedRate','linked pulse','trunk trunk_noID','trunk trunk_reverse','linked linked_noID','linked linked_reverse']
    if not big:pairs+=['read oldLocal','flow read','flow flow_flip','fuse flow','fuse fuse_wrong','fuse fuse_cut','clock read','clock oldLocal','clock stats_clock','clock stats_ordered','memory clock','memory memory_fixed','memory memory_flip','pair memory','align memory','align add','align swapTrain','align align_wrong','add memory','add add_cut','ordered undirected','temporal localTime','temporal shuffleTime','temporal temporal_cut','temporal temporal_wrong','temporal staticCross','stats_clock stats_direction','stats_ordered stats_undirected','fedRate stats_ordered','pulse stats_ordered','fedRate flat','pulse individual','trunk stats_ordered','linked stats_ordered']
    pairs+=['affinity_fixed affinity_base','affinity_fixed affinity_permuted','neighbor anchor','neighbor neighbor_wrong','neighbor neighbor_cut','neighbor neighbor_scoreOnly','neighbor neighbor_stateOnly','neighbor neighbor_sym','neighbor neighbor_reverse','neighbor neighbor_noID','neighbor anchor_plus','neighbor affinity_fixed','neighbor affinity_base','anchor affinity_base','context anchor','context context_wrong','context context_cut','anchor_plus anchor','neighbor pulse']
    pairs+=['rate_itemLocal rate_base','rate_sequenceLocal rate_base','rate_sequenceLocal rate_itemLocal','rate_sequenceLocal rate_bag','rate_bag rate_activity','rate_sequenceFed rate_sequenceLocal','rate_sequenceBlend rate_sequenceLocal','rate_cross rate_sequenceLocal','rate_cross rate_crossCut','rate_cross rate_crossWrong','rateLocal rate_base','rateLocal anchor','rateLocal rate_sequenceLocal','rateFed rate_sequenceBlend','rateCross rate_cross','rateFed rateLocal','rateCross rateLocal','rateCross rateFed','rateFed rateFed_cut','rateCross rateCross_wrong','rateCross rateCross_cut','rateCross rate_base','rateFed rate_base','rateCross neighbor','rateCross rate_sequenceLocal','rateFed rate_sequenceLocal']
    for k in ['rateLocal','rateFed','rateCross']:
        for suffix in ['sym','reverse','noID']:pairs.append(f'{k} {k}_{suffix}')
    pairs+=['iso_half iso_own','iso_poolHalf iso_half','iso_external iso_half','iso_external iso_own','iso_externalOnly iso_own','iso_avg iso_third','iso_half rate_base','iso_poolHalf rate_base']
    pairs+=['rateFed rateShrink','rateShrink rateLocal','rateShrink rate_base','rateShrink iso_half','rateShrink rateShrink_noID','rateShrink rateShrink_reverse']
    pairs=[tuple(p.split()) for p in pairs if all(k in raw and summary[k]['seeds']==seeds for k in p.split())]
    res=report['contrasts']={}
    for a,b in pairs:
        delta=np.array(summary[a]['seedMetrics'])-summary[b]['seedMetrics']
        res[a+'-'+b]=dict(delta=delta.mean(0).tolist(),seedMRR=delta[:,:,0].T.tolist())
    # One draw per distinct user. In every draw, preserve the user's queries in all domains.
    for protocol in [0,1]:
        effects=[np.stack([raw[a][i][protocol,:,0]-raw[b][i][protocol,:,0] for a,b in pairs],1) for i in range(len(ix))]
        rng=np.random.default_rng(7702);boot=[]
        for _ in range(40):
            draw=rng.integers(0,len(ids),size=(50,len(ids)))
            ct=np.bincount((draw+np.arange(len(draw))[:,None]*len(ids)).ravel(),minlength=len(draw)*len(ids)).reshape(len(draw),-1)
            boot.append(np.mean([ct[:,ind]@v/ct[:,ind].sum(1,keepdims=True) for ind,v in zip(ix,effects)],0))
        interval=np.percentile(np.concatenate(boot),[2.5,97.5],axis=0)
        for j,(a,b) in enumerate(pairs):
            res[a+'-'+b][['sampleCI','fullCI'][protocol]]=interval[:,j].tolist()
    (export/(name+'_summary.json')).write_text(json.dumps(report,indent=1))
    for k in cases:
        if '_' not in k or k.startswith('stats_'):print(name,k,np.round(np.asarray(summary[k]['all'])[:,0],4))
if __name__=='__main__':summarize('expanded' in sys.argv)
