"""Build the compact results page from archived aggregate records, without reading private IDs."""
from pathlib import Path
import json,csv
import numpy as np
root=Path(__file__).parent
names=['douban','shop','amazon','amazon3']
labels=dict(zip(names,['豆瓣书影音','REES46 商城','Amazon 音乐与图书','Amazon 音乐、图书与影视']))
def read(n):return json.loads((root/(n+'_direct.json')).read_text())
def order(n,k,case):
    with (root/(n+'_order.csv')).open() as f:
        return np.mean([float(r['MRR']) for r in csv.DictReader(f) if r['model']==k and r['condition']==case and r['domain']=='macro'])
def fmt(values):return ' | '.join(f'{x:.3f}' for x in values)
out=['# FedHCDR 序列化实测','',
'所有指标乘 100，先按域等权再按种子平均。每个模型按验证宏 MRR 恢复同轮权重。原静态任务不列入本表。[实验定义与命令](README.md)。','']
for n in names:
    data=read(n)
    out.extend(['## '+labels[n],'',f"测试 {data['test_rows']:,} 条，其中 {data['overlap_rows']:,} 条有跨域训练历史。域次序为 "+'、'.join(data['domain_names'])+f"。[逐域逐种子]({n}_runs.csv) · [用户配对区间]({n}_direct.json) · [顺序干预]({n}_order.csv) · [来源域时序]({n}_transfer.json)",'',
    '|方法|种子数|MRR|HR@10|NDCG@10|逐域 MRR|','|---|---:|---:|---:|---:|---|'])
    for k in ['itemcos','local','FedContrastVAE','FedDCSR','FairFRL','direct','localH','mean','seqMix','stream','bagStream','lastH','localStream','plainStream','local_graph','localH_graph','direct_graph','direct_aligned','mean_aligned','direct_shuffled']:
        if k not in data['results']:continue
        q=data['results'][k]
        num='固定' if k=='itemcos' else str(len(q['seeds']))
        out.append(f"|{k}|{num}|{fmt(q['macro'])}|"+' / '.join(f'{v[0]:.3f}' for v in q['domain'])+'|')
    out.extend(['','|同一权重|原序 MRR|完全打乱|保留末项、其余打乱|全目录原序 MRR|','|---|---:|---:|---:|---:|'])
    for k in ['direct','stream','bagStream','lastH','localStream','plainStream']:
        if k not in data['results']:continue
        out.append('|'+k+'|'+fmt([order(n,k,t) for t in ('sample','shuffle','keep_last','full')])+'|')
    out.extend(['','|比较|MRR 差值（百分点）|用户配对 95% 区间|','|---|---:|---:|'])
    for k in ['stream minus FedDCSR','stream minus bagStream','stream minus localStream','stream minus plainStream','lastH minus bagStream','lastH minus stream','direct_aligned minus direct_shuffled','direct_aligned minus localH_graph']:
        if k not in data['MRR_contrasts']:continue
        q=data['MRR_contrasts'][k]
        out.append('|'+k.replace(' minus ',' − ')+f"|{q['mean']:+.3f}|[{q['paired_user_95'][0]:+.3f}, {q['paired_user_95'][1]:+.3f}]|")
    out.append('')
out.append('单种子为 42，三种子为 42、2026、2027。比较时按共同种子配对。带融合后缀的结果单独理解。全目录只屏蔽当前历史窗口，采样候选排除全部已知交互，因此两列差异同时包含候选规模与排除规则差异。探索性区间未校正多重比较。')
(root/'结果.md').write_text('\n'.join(out)+'\n',encoding='utf8')
