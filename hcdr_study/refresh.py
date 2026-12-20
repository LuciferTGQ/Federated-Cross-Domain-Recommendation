"""Regenerate the compact training ledger and final conditional comparisons from completed runs."""
import sys,json,subprocess
from pathlib import Path
from measure import scenes,seeds,study
def call(name,*args):
    subprocess.run([sys.executable,'-X','utf8','-u',f'hcdr_study/{name}.py',*args],check=True)
def fmt(v):return ' / '.join(f'{e:.3f}' for e in v)
call('summary')
report=json.loads(Path('hcdr_study/results.json').read_text())
doc=['# 端到端训练记录','','三项为 MRR / HR@10 / NDCG@10（%）。D 为新版打分，DL 只共同初始化，DP 加邻居投票，N 去掉共现。与外域 SVD 商品画像分表。','']
for scene in scenes:
    y=report[scene]
    doc+=['## '+scene,'','|方法|种子|最佳轮 / 总轮|验证 MRR|测试三项|分钟|','|---|---:|---|---:|---|---:|']
    for arm in ['D','DP','DL','N']:
        for s in seeds if arm!='N' else [42]:
            k=f'{arm}-{s}'
            if k not in y['runs']:
                doc.append(f'|{arm}|{s}|未汇总|—|—|—|')
                continue
            a=y['runs'][k]
            doc.append(f"|{arm}|{s}|{a['best']} / {a['rounds']}|{a['valid_mrr']:.3f}|{fmt(a['scores'])}|{a['seconds']/60:.1f}|")
    doc+=['']
    for k,a in y['training'].items():
        doc.append(f"- {k} 三种子平均 {fmt(a['avg'])}，样本标准差 {fmt(a['sd'])}。")
    for k,a in y['training_differences'].items():
        ci=a['ci95']
        doc.append(f"- {k}，{len(a['seed_delta'])} 个种子，差值 {fmt(a['delta'])} 个百分点，MRR 用户配对区间 [{ci[0][0]:.3f}, {ci[1][0]:.3f}]。")
    doc.append('')
    if len(y['runs'])==10:
        f=Path('hcdr_study/factorial-'+scene+'.json')
        if not f.exists():call('factorial',scene)
        scores=json.loads(f.read_text())['test']
        doc+=['### 固定校准后替换主干和外域消息','','|主干|无额外商品画像|有额外商品画像|','|---|---|---|']
        for title,a,b in [('只共同初始化','local','messages'),('原联邦通信','backbone','both')]:
            doc.append('|'+title+'|'+fmt(scores['scores'][a]['avg'])+'|'+fmt(scores['scores'][b]['avg'])+'|')
        doc+=['','沿用 D 的验证系数。'+('豆瓣的神经系数为零，两种主干相同是公式决定的。' if scene=='BMM' else 'FKCB 三种子神经系数为 2、1、1，均对两个主干相同。'),'']
        for k in ['both minus messages','both minus backbone','interaction','D42 minus N42_cos','N42_cos minus N42']:
            a=scores['gaps'][k]
            doc.append(f"- {k}，{len(a['seed_delta'])} 个种子，差值 {fmt(a['delta'])} 个百分点。")
        doc.append('')
Path('hcdr_study/training.md').write_text('\n'.join(doc).rstrip()+'\n',encoding='utf8')
