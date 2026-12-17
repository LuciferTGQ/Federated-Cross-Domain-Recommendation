"""Account-paired comparisons of the fixed aggregation arms. No data rows exported."""
import numpy as np,json,re
from pathlib import Path
root=Path('private/agg')
out=Path('contribution')
report={}
md=['# FedHCDR 聚合实验','', 'MRR / HR@10 / NDCG@10（%）按域等权，种子 42。Jain 为各域 MRR 均衡程度。各组采用同一批独立选模用户与同轮打分头。','']
def metric(r):return np.stack([1/r,r<=10,(r<=10)/np.log2(r+1)],1)*100
def fmt(row):return ' / '.join('%.3f'%z for z in row)
for s in ['BMM','FKCB']:
    groups={}
    masks=[]
    first=None
    runs=report[s]={}
    for arm in ['size','uniform','fair','scaled']:
        p=root/(s+'-'+arm)
        if not (p/'run.json').exists():continue
        t=json.loads((p/'run.json').read_text())
        if t['exit']:continue
        w=p/'work'
        domains=t['domains']
        log=next((w/'log'/('domain_'+s)).glob('*.log')).read_text(encoding='utf8')
        sel=re.findall(r'Selected round (\d+), validation MRR ([0-9.]+)',log)
        best=int(sel[-1][0])
        t.update(selected=best,valid=[float(x) for x in re.findall(r'\| MRR: ([0-9.]+)',log.split('| Test:')[0])],
                 trajectory=[json.loads(line) for line in (w/'contributions.jsonl').read_text().splitlines()])
        t['max_weight_dist_uniform_new']=float(np.max(np.abs(np.array([r['softmax'] for r in t['trajectory']])-1/len(domains))))
        per=[]
        for d in domains:
            u=np.load(w/(d+'-order.npy'))
            rank=np.load(w/'log'/(d+'-ranks.npy'))
            if first is None:first=np.sort(u)
            assert np.array_equal(first,np.sort(u)) and len(u)==len(np.unique(u))==len(rank)
            per.append(metric(rank[np.argsort(u)]))
            if len(masks)<len(domains):
                data=w/'data'/(d+'_'+s)
                known={tuple(x) for split in ['train','valid'] for x in np.loadtxt(data/(split+'_data.txt'),dtype=int)}
                target=dict(np.loadtxt(data/'test_data.txt',dtype=int))
                masks.append(np.array([(k,target[k]) not in known for k in first]))
        a=groups[arm]=np.stack(per)
        scores=a.mean(1)
        t['test']={d:v.tolist() for d,v in zip(domains,scores)}
        t.update(average=scores.mean(0).tolist(),novel=np.mean([v[m].mean(0) for v,m in zip(a,masks)],axis=0).tolist(),jain_mrr=float(scores[:,0].mean()**2/(scores[:,0]**2).mean()),n=len(first),novel_n=[int(m.sum()) for m in masks])
        runs[arm]=t
    if not groups:continue
    md+=['','## '+s,'','|方案|最佳 / 总轮|分钟|'+ '|'.join(domains)+'|平均|未见交互平均|Jain|','|---|'+'---:|'*(5+len(domains))]
    for arm in groups:
        t=runs[arm]
        md.append('|'+arm+'|%d / %d|%.1f|'%(t['selected'],len(t['valid']),t['seconds']/60)+'|'.join(fmt(x) for x in list(t['test'].values())+[t['average'],t['novel']])+'|%.4f|'%t['jain_mrr'])
    md+=['','未见交互排除训练和验证中出现过的正对，保持候选不变。各域同一批测试用户共 %d 人，逐域未见目标数为 %s。'%(t['n'],'、'.join(map(str,t['novel_n']))),'',
         '|配对差，百分点|MRR 及区间|HR@10 及区间|NDCG@10 及区间|','|---|---:|---:|---:|']
    runs['paired']={}
    for a,b in [('fair','size'),('uniform','size'),('fair','uniform'),('scaled','size'),('scaled','uniform')]:
        if a not in groups or b not in groups:continue
        delta=(groups[a]-groups[b]).mean(0)
        rng=np.random.default_rng(42)
        sample=np.concatenate([delta[rng.integers(0,len(delta),(100,len(delta)))].mean(1) for _ in range(20)])
        rows=np.vstack((delta.mean(0),np.quantile(sample,[.025,.975],axis=0))).T
        runs['paired'][a+'-'+b]=rows.tolist()
        md.append('|'+a+' − '+b+'|'+'|'.join('%+.3f [%+.3f, %+.3f]'%tuple(z) for z in rows)+'|')
md+=['','区间为按共同用户配对抽样 2,000 次的 95% 百分位区间，只反映固定训练输出的用户波动。']
(out/'results.json').write_text(json.dumps(report,indent=2))
(out/'聚合实测.md').write_text('\n'.join(md)+'\n',encoding='utf8')
print('\n'.join(md))
