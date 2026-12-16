"""Aggregate actual ranks, exact expected MostPop tie metrics and user-paired intervals."""
from pathlib import Path
import json, re
import numpy as np
from douban_raw import DOM
from run_douban import methods

def scores(rank):
    return np.stack([1./rank,rank<=10,(rank<=10)/np.log2(rank+1)],axis=-1)*100

def popularity(domain,scenario):
    # Expected metric over every possible order within a tied frequency block.
    folder=Path('work/data')/(domain+'_'+scenario)
    train=np.loadtxt(folder/'train_data.txt',dtype=int)
    counts=np.bincount(train[:,1])
    u,i=np.loadtxt(folder/'test_data.txt',dtype=int).T
    assert np.array_equal(u,np.arange(len(u)))
    pos=counts[i,None]
    neg=counts[np.load(folder/'test_neg.npy')]
    lo=(neg>pos).sum(1)
    hi=(neg>=pos).sum(1)+1
    cumulative=np.vstack([np.zeros(3),scores(np.arange(1,1001)).cumsum(0)])
    return (cumulative[hi]-cumulative[lo])/(hi-lo)[:,None]

def main(DOM=DOM, methods=methods, title='豆瓣', prefix='douban', report='豆瓣三域基线验证.md'):
    scenario = ''.join(d[0] for d in DOM)
    names = '图书|电影|音乐' if scenario=='BMM' else '电子产品|家电|电脑'
    runs={}
    for file in sorted(Path('runs').glob(scenario+'-*/run.json')):
        config=json.loads(file.read_text())
        if config['status']=='complete':
            name=config['label']
            if name in runs: raise ValueError('Use a clean runs directory or specify one cohort')
            runs[name]=(file.parent,config)
    data={}
    result={}
    for name in methods:
        path,cfg=runs[name]
        log=next((path/'log').glob('*/*.log')).read_text(encoding='utf8',errors='replace')
        best,mrr=re.findall(r'Selected round (\d+), validation MRR ([.\d]+)',log)[-1]
        curve=[float(t) for t in re.findall(r'Epoch[1-9]\d* Valid:\s+[^\n]*?\| MRR: ([.\d]+)',log)]
        obj=dict(run=path.name,seconds=round(cfg['seconds'],2),best=int(best),valid_mrr_pct=float(mrr)*100,
                 rounds=len(curve),validation_mrr_rounded=curve,
                 peak_mib=list(map(float,re.search(r'Peak allocated MiB ([.\d]+), reserved MiB ([.\d]+)',log).groups())),
                 best_checkpoint_bytes=sum(f.stat().st_size for f in (path/'weights').glob('**/client*.pt')))
        result[name]=obj
        if name=='smoke': continue
        data[name]=np.stack([scores(np.load(path/'log'/(d+'-ranks.npy'))) for d in DOM],axis=1)
    data['MostPop']=np.stack([popularity(d,scenario) for d in DOM],axis=1)
    result['MostPop']={}
    for name,x in data.items():
        result[name]['pct']=dict(zip([*DOM,'average'],[*x.mean(0).tolist(),x.mean((0,1)).tolist()]))
    # A popularity diagnostic fixed using training support only.
    support=[]
    for d in DOM:
        f=Path('work/data')/(d+'_'+scenario)
        counts=np.bincount(np.loadtxt(f/'train_data.txt',dtype=int)[:,1])
        support.append(counts[np.loadtxt(f/'test_data.txt',dtype=int)[:,1]])
    support=np.column_stack(support)
    for name,x in data.items():
        result[name]['support_groups']={
            k:dict(n=int(mask.sum()),hits=float(x[mask][:,1].sum()/100),pct=x[mask].mean(0).tolist())
            for k,mask in [('1-9',support<10),('10-29',(support>=10)&(support<30)),('30+',support>=30)]}
    rng=np.random.default_rng(42)
    n=len(data['FedHCDR'])
    draws=rng.integers(n,size=(2000,n),dtype=np.int32)
    for name,x in data.items():
        if name=='FedHCDR': continue
        diff=(data['FedHCDR']-x).mean(1)
        ci=np.quantile(diff[draws].mean(1),[.025,.975],axis=0)
        result[name]['FedHCDR_minus_method_pp']=[diff.mean(0).tolist(),*ci.tolist()]
    Path(prefix+'_results.json').write_text(json.dumps(result,indent=2))
    rows=[f'# {title}三域实验明细','','单位为 %，每格按 MRR / HR@10 / NDCG@10 排列。三域等权。','',
          f'|方法|{names}|平均|','|---|---:|---:|---:|---:|']
    for name in data:
        rows.append('|'+name+'|'+'|'.join(' / '.join(f'{q:.2f}' for q in v) for v in result[name]['pct'].values())+'|')
    rows+=['','## 按用户配对的差值','','FedHCDR 减去各方法，单位为百分点。括号为 2,000 次用户重采样的 95% 百分位区间。每次同时抽取一个用户在三个域中的结果。区间以当前划分、候选集和模型为条件，未覆盖重训波动。','',
           '|对照|MRR|HR@10|NDCG@10|','|---|---:|---:|---:|']
    for name,obj in result.items():
        if 'FedHCDR_minus_method_pp' in obj:
            rows.append('|'+name+'|'+'|'.join(f'{a:+.2f} ({l:+.2f}, {h:+.2f})' for a,l,h in zip(*obj['FedHCDR_minus_method_pp']))+'|')
    rows+=['','## 按测试正例的训练交互数分组','',f'分组只使用目标物品在本域训练集的交互次数，汇集三个域的 {support.size:,} 个测试目标。数值为 HR@10（%）。分组仅用于描述，未用于选模。','',
           '|训练交互数|目标数|'+'|'.join(data)+'|','|---|---:|'+'---:|'*len(data)]
    for key,group in result['FedHCDR']['support_groups'].items():
        rows.append(f"|{key}|{group['n']}|"+'|'.join(f"{result[name]['support_groups'][key]['pct'][1]:.2f}" for name in data)+'|')
    rows+=['','## 运行记录' ,'','用时包括进程启动、数据加载、验证、存盘与末次评价。MiB 为 PyTorch 峰值已分配 / 已保留显存，权重为三域最佳模型和打分头合计。首行仅为验证集冒烟，不参与对比。','',
           '|运行目录名|最佳轮 / 结束轮|最佳验证 MRR %|秒|显存 MiB|权重 MiB|','|---|---:|---:|---:|---:|---:|']
    for name in methods:
        m=result[name]
        rows.append(f"|{m['run']}|{m['best']} / {m['rounds']}|{m['valid_mrr_pct']:.3f}|{m['seconds']:.1f}|{m['peak_mib'][0]:.0f} / {m['peak_mib'][1]:.0f}|{m['best_checkpoint_bytes']/2**20:.1f}|")
    rows+=['',f'MostPop 只按各域训练交互次数排序，遇到并列取所有可能名次的指标期望，无需训练。LocalMF 和 FedMF 使用 NeuMF。FedMF 保留可训练的用户表，详见[研究报告]({report})。','']
    Path(title+'实验明细.md').write_text('\n'.join(rows),encoding='utf8')
if __name__=='__main__':
    main()
