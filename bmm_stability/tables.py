"""Combine per-split estimates, giving every split equal weight."""
from train import *
def read(k):return json.loads((out/f'{k}.json').read_text())
def fmt(a):return ' / '.join(f'{x:.3f}' for x in a)
def delta(a):return ' / '.join(f'{x:+.3f}' for x in a)
def table(header,rows):
    return '\n'.join(['|'+'|'.join(header)+'|','|'+'---|'*len(header)]+['|'+'|'.join(map(str,r))+'|' for r in rows])
def profile_table():
    p=read('profiles')
    data={}
    for s in splits:
        q=p['by_run'][str(s)]
        data[s]=dict(base=np.array(q['base']['avg']))
        for k in ['mean','shrink','guard']:
            data[s][k]=np.mean([q[f'{k}-{v}']['avg'] for v in views],0)
    rows=[[s,*[fmt(a) for a in data[s].values()]] for s in splits]
    for tag,g in [('全部',splits),('仅新增',splits[1:])]:
        rows.append([tag,*[fmt(np.mean([data[s][k] for s in g],0)) for k in data[42]]])
    ident=read('identity')
    cols=['划分','无画像','普通均值距离','收缩距离','收缩＋首位保护']
    rows2=[]
    for k in ['mean','shrink','guard']:
        r=p['all'][k]
        rows2.append([k,*[f'{x[0]:+.3f}' for x in r['by_split']],delta(r['avg']),' / '.join(str(n) for n in r['wins'])])
    lines=['# 旧豆瓣逐划分结果','均为 MRR / HR@10 / NDCG@10 乘 100，先等权平均三个域，再平均 SVD 种子。画像实验固定神经权重 0。',table(cols,rows),
        '## 相对无画像的差值','前四个数为各划分 MRR 变化。末列为 12 个组合中三指标分别严格高于无画像的次数。',table(['方法',*map(str,splits),'平均增量','提高次数'],rows2),
        '## 正确对齐减去打乱查询用户','只换查询用户，保持中心与系数。按来源域训练活跃度排序，约 32 人一组，组内随机无自映射轮换。',table(['划分','普通','收缩'],[[s,*[delta(np.mean([ident[str(s)][f'{t}-{v}']['aligned_minus_misaligned'] for v in views],0)) for t in ['mean','shrink']]] for s in splits])]
    return lines
def neural_table():
    data=read('neural-test')
    hist=read('history-test')
    vals={s:read(f'validation-{s}') for s in splits}
    order=['D','center','high','W','Wcenter']
    selection=[];logs=[]
    for s in splits:
        selection.append([s,*[vals[s]['chosen'][k] for k in order]])
        for k in ['D','W']:
            t=vals[s]['train'][k]
            q=[vals[s]['energy'][d][k] for d in domains]
            logs.append([s,k,f"{t['best']}/{t['rounds']}",f"{t['seconds']:.0f}",f"{t['valid']:.3f}",
             *[f"{100*np.mean([row[j] for row in q]):.5f}%" for j in ['init','lo_common','sum_common']]])
    for s in splits:
        for k,r in hist[str(s)].items():data[str(s)]['history-'+k]=r
    results=[]
    for k in data['42']:
        y=np.array([data[str(s)][k]['avg'] for s in splits])
        results.append([k,*[f'{u[0]:.3f}' for u in y],fmt(y.mean(0)),fmt(y[1:].mean(0))])
    return ['## 神经分支','D 为前阶段打分版，W 只调整随机游走输入。初始差异占比为不同用户相对均值的平方离差除以总平方和。公共分量占比为商品在用户上取均值后跨商品的方差，除以逐用户的商品分数方差均值。',table(['划分','模型','最佳/总轮','训练秒','验证 MRR','初始差异','低通公共','双支公共'],logs),
        '验证宏 MRR 选定的神经系数。center 扣除两支各自的跨用户商品均分，high 单用高通。',table(['划分',*order],selection),
        '测试集前四列为 MRR。raw 为原共现加双支，one 为新校准加固定系数 1，val 为新校准加验证选系数。画像组合沿用无画像时选中的系数。history 是用商品向量的历史均值构造用户向量，init 不训练。',table(['方法',*map(str,splits),'全部','仅新增'],results)]
if __name__=='__main__':
    manifest={s:json.loads((folder(s)/'ready.json').read_text()) for s in splits[1:]}
    (out/'splits.json').write_text(json.dumps(manifest,indent=1))
    lines=profile_table()
    if (out/'neural-test.json').exists() and (out/'history-test.json').exists():lines+=neural_table()
    (out/'results.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')
