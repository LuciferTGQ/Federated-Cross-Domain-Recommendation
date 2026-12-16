"""Aggregate stored ranks by shared user. No test-set model selection."""
from pathlib import Path
import numpy as np
import json
from study_data import SCENES,metrics

def show(x):
    return ' / '.join(f'{i:.3f}' for i in x[:3])

def interval(delta):
    rng=np.random.default_rng(42)
    boot=delta[rng.integers(len(delta),size=(2000,len(delta)),dtype=np.int32)].mean(1)
    lo,hi=np.quantile(boot,[.025,.975])
    return f'{delta.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]'

def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def table(header):
    return ['','|'+'|'.join(header)+'|','|'+'---|'*len(header)]

lines=['# 目标域、强基线与迁移对照','','指标顺序均为 MRR / HR@10 / NDCG@10，单位为 %。方括号为按用户配对重采样 2,000 次的 MRR 差值 95% 百分位区间，单位为百分点。每次抽取同一用户在各域和种子下的整组结果。仅覆盖固定模型和测试用户的抽样波动。','','## FedGCDR 目标域实验']
lines+=table(['运行','源域迁移验证 MRR','单域验证 MRR','测试有迁移','测试单域','迁移减单域','各阶段合计秒'])
grouped={}
for file in sorted(Path('study/graph').glob('*.json')):
    obj=read(file)
    c=obj['config']
    t=c['target']
    h=obj['history']
    seconds=sum(s['seconds'] for s in h.values())+sum(h[t+'-'+k][t+'-mf']['seconds'] for k in ['source','single'])
    cols=[file.stem,*[f"{obj['models'][k][0]:.3f}" for k in ('source','single')]]
    if obj['test']:
        cols.extend([show(obj['test'][k]) for k in ('source','single')])
        delta=100*(1/np.load(Path('private/graph')/file.stem/'source-test.npy')-1/np.load(Path('private/graph')/file.stem/'single-test.npy'))
        cols.append(interval(delta))
        if file.stem.endswith(('-paper','-s2')):
            grouped.setdefault(t,[]).append(delta)
    else:
        cols+=['仅验证','仅验证','—']
    lines.append('|'+'|'.join(cols+[f'{seconds:.1f}'])+'|')
lines+=['','paper 和 s2 为论文维度与学习率，分别用 42 和 2026。code 为仓库维度和学习率，mapped 为末次前向也使用映射，dp 为加噪路径。阶段耗时含两种目标训练和各自微调，不含读盘与初始化。','']
for t,delta in grouped.items():
    lines.append(f'- {t} 两种子平均迁移差 {interval(np.mean(delta,axis=0))}')
lines+=['','## 各场景迁移机制检查','','FKCB 骨干为配对版，豆瓣与商城为原版同轮头。第一轮强行混合的 local 和 conditional、第二轮的独立参考及学习权重对照均保留。']
for scene in ('FKCB','BMM','EAC'):
    files=sorted(Path('study').glob(f'v2-{scene}-*-test.json'))
    records=sorted([read(f) for f in files],key=lambda r:r['seed'])
    lines+=['',f'### {scene}']
    lines+=table(['方法']+[str(r['seed']) for r in records])
    for k in records[0]['avg']:
        lines.append('|'+k+'|'+'|'.join(show(r['avg'][k]) for r in records)+'|')
    lines+=table(['域 / 两种子平均或单次','原骨干','EASE100','本地参考','真实外域等权','错位等权','按域校准','活跃分组'])
    methods=['backbone','ease100','reference','aligned_mean','equal_null','calibrated','stratified']
    deltas=[]
    for d in SCENES[scene]:
        all_ranks=[]
        for r in records:
            with np.load(Path('private/results')/f"{scene}-{r['seed']}"/f'v2-test-{d}.npz') as f:
                counts=f['counts']
                all_ranks.append(np.stack([100/f[k] for k in methods],axis=1))
        mean=np.mean(all_ranks,axis=0)
        lines.append('|'+d+'|'+'|'.join(f'{q:.3f}' for q in mean.mean(0))+'|')
        cuts=np.quantile(counts,[1/3,2/3])
        deltas.append((np.searchsorted(cuts,counts),mean[:,3:4]-mean[:,[2,4,5,6]]))
    lines+=['','按域内训练交互数的三分位点分组，边界并列归入较低组。各组内先求域均值，再等权平均。']
    lines+=table(['等权真实外域减对照','全体与区间','低活跃','中活跃','高活跃'])
    for j,name in enumerate(['本地参考','等权错位','按域校准','分组校准']):
        diff=np.mean([m[:,j] for _,m in deltas],axis=0)
        groups=[np.mean([m[g==i,j].mean() for g,m in deltas]) for i in range(3)]
        lines.append('|'+name+'|'+interval(diff)+'|'+'|'.join(f'{q:+.3f}' for q in groups)+'|')
Path('study/实验对照.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
