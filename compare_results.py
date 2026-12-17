"""Aggregate only completed experiments. Keep target directions, seeds and checks separate."""
from pathlib import Path
import json,numpy as np
dest=Path('comparison')
def read(f):return json.loads(Path(f).read_text(encoding='utf8'))
def fmt(a):return ' / '.join(f'{z:.3f}' for z in a)
def effects(delta):
    rng=np.random.default_rng(42)
    n=len(delta)
    group=np.concatenate([delta[rng.integers(n,size=(100,n))].mean(1) for _ in range(20)])
    lo,hi=np.quantile(group,[.025,.975])
    return f'{np.mean(delta):+.3f} [{lo:+.3f}, {hi:+.3f}]'
lines=['# 按场景复核迁移收益','','数值均为百分数。差值单位为百分点。95% 区间来自 2,000 次配对用户抽样，先按种子平均每名用户的收益。仅反映已训练模型和当前划分上的用户波动。','',
'## Amazon-Dual 近似重建','','每格按 HR@10 / NDCG@10 排列。单域为相同预算继续训练的去源对照。无映射保留虚拟邻居、辅助损失与微调。','',
'|目标|种子|去源|无映射|有映射|','|---|---:|---:|---:|---:|']
for d in ['CDs_and_Vinyl','Books']:
    vals=[]
    cold=np.load('private/dual/'+d+'.npz')
    seen=np.isin(cold['test'][:,0],cold['train'][:,1])
    for seed in (42,2026,2027):
        ranks=np.stack([np.load(f'private/dual/{seed}/{d}{m}.npy') for m in ('single','unmapped','source')])
        vals.append(100*np.stack([ranks<=10,(ranks<=10)/np.log2(1+ranks)],2))
        lines.append('|'+d+'|'+str(seed)+'|'+'|'.join(map(fmt,vals[-1].mean(1)))+'|')
    a=np.mean(vals,0)
    lines.append('|'+d+'|平均|'+'|'.join(map(fmt,a.mean(1)))+'|')
    for mask,tag in [(seen,'训练有支持'),(~seen,'训练无支持')]:
        lines.append('|'+d+'|'+tag+' '+str(mask.sum())+'|'+'|'.join(map(fmt,a[:,mask].mean(1)))+'|')
    lines.append('|'+d+'|有映射减去源|'+effects(a[2,:,0]-a[0,:,0])+'（HR）|'+effects(a[2,:,1]-a[0,:,1])+'（NDCG）|—|')
lines+=['','## 固定 FKCB、豆瓣 1+999 候选','','按 MRR / HR@10 / NDCG@10 排列。每个目标独立训练，场景等权。','',
'|场景|目标|去源|FedGCDR 适配|MRR 差|','|---|---|---:|---:|---:|']
for s,ds in [('FKCB',['food','kitchen','cloth','beauty']),('BMM',['book','movie','music'])]:
    means=[]
    for d in ds:
        runs=[]
        for suffix in ['paper','s2']:
            run=d+'-'+suffix
            p=Path('private/graph')/run
            if not p.exists():p=Path('../FedCDR-Study/private/graph')/run
            ranks=np.stack([np.load(p/(k+'-test.npy')) for k in ('single','source')])
            runs.append(100*np.stack([1/ranks,ranks<=10,(ranks<=10)/np.log2(1+ranks)],2))
        means.append(np.mean(runs,0))
    for d,a in zip(ds+['平均'],means+[np.mean(means,0)]):
        lines.append('|'+s+'|'+d+'|'+'|'.join(map(fmt,a.mean(1)))+'|'+effects(a[1,:,0]-a[0,:,0])+'|')
lines+=['','## MovieLens-100K 个人物品表与共享物品表','','同一批训练得到的个人用户头，分别按各自的验证 HR@10 选轮。']
p=Path('private/pf-42')
a,b=[np.load(p/(k+'.npy')) for k in ('personal','shared')]
lines+=['','- HR@10 差 '+effects(100.*(a<=10)-100.*(b<=10)),'- NDCG@10 差 '+effects(100*(a<=10)/np.log2(a+1)-100*(b<=10)/np.log2(b+1))]
lines+=['','## 序列模型权重独立复核','','与 FedSASRec 使用相同测试候选。末列按原始训练序列行数加权，其余为域等权。每格按 MRR / HR@10 / NDCG@10 排列。','',
'|模型|等权|按训练规模加权|','|---|---:|---:|']
weights={r[0]:r[-1] for r in read(dest/'seq-FKCB.json') if r[1]=='train_data.txt'}
for file in sorted(dest.glob('*-eval.json')):
    item=read(file)
    v=item['domains']
    w=np.average([v[d]['common']['metrics'] for d in v],weights=[weights[d] for d in v],axis=0)
    lines.append('|'+file.stem[:-5]+'|'+fmt(item['avg']['common'])+'|'+fmt(w)+'|')
lines+=['','### 四域序列测试明细','','Food、Kitchen、Clothing、Beauty 的单元格依次为 MRR / HR@10 / NDCG@10（%）。FairFRL_Fed 是中断时保存的各域权重，仅供排查。FairFRL_Fed-chunk 为完整训练后的官方实际测试权重。','',
'|模型|Food|Kitchen|Clothing|Beauty|','|---|---:|---:|---:|---:|']
for file in sorted(dest.glob('*-eval.json')):
    item=read(file)
    lines.append('|'+file.stem[:-5]+'|'+'|'.join(fmt(item['domains'][d]['common']['metrics']) for d in ('Food','Kitchen','Clothing','Beauty'))+'|')
lines+=['','## 静态 FKCB，统一同轮打分头','','来自训练结束或独立恢复时的 Test 段。每格 MRR / HR@10 / NDCG@10（%）。','',
'|方法|最佳轮 / 完成轮|Food|Kitchen|Clothing|Beauty|平均|','|---|---:|---:|---:|---:|---:|---:|']
for label,v in read(dest/'training.json').items():
    if '-FKCB' not in label or 'test' not in v:continue
    row=v['test']
    def pct(a):return ' / '.join(f'{100*i:.2f}' for i in a)
    lines.append('|'+label.split('-')[0]+'|'+str(v['saved'][-1])+' / '+str(len(v['validation']))+'|'+'|'.join(pct(row['domains'][d]) for d in ('Food','Kitchen','Clothing','Beauty'))+'|'+pct(row['average'])+'|')
(dest/'逐场景实测.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
