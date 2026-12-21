"""User-paired differences for the augmented neural branch; average correlated splits first."""
from compare_aug import *
def report(runs):
    pairs=[('A-val','base'),('A-raw','D-raw'),('A-val','A-val-wrong'),('A-raw','A-wrong'),
           ('A-val','shrink'),('shrink-A','A-val'),('mean-A','A-val')]
    y={k:np.stack([a[k] for a in runs]) for k in runs[0]}
    n=y['base'].shape[2]
    rng=np.random.default_rng(413)
    boot=rng.multinomial(n,np.full(n,1/n),size=3000)/n
    record={}
    for k,j in pairs:
        g=y[k]-y[j]
        interval=np.quantile(boot@g.mean((0,1)),[.025,.975],axis=0)
        record[k+' minus '+j]=dict(avg=rnd(g.mean((0,1,2))),by_domain=rnd(g.mean((0,2))),paired_95=rnd(interval))
    return record
if __name__=='__main__':
    runs=[evaluate_aug(s) for s in splits]
    save('paired-aug',dict(all=report(runs),fresh=report(runs[1:])))
    results={}
    for s,run in zip(splits,runs):
        q=read(f'augmented-{s}')
        results[s]=dict(choice={k:grid[np.argmax(np.array(v)[:,0])] for k,v in q['avg'].items()},
            scores={k:dict(avg=rnd(a.mean((0,1))),domains=rnd(a.mean(1))) for k,a in run.items()})
    save('augmented-test',results)
    rows=[]
    for k in results[42]['scores']:
        y=np.array([results[s]['scores'][k]['avg'] for s in splits])
        rows.append([k,*[f'{u[0]:.3f}' for u in y],fmt(y.mean(0)),fmt(y[1:].mean(0))])
    meta=[]
    for s in splits:
        q=read(f'augmented-{s}')
        a=q['train']
        meta.append([s,f"{a['best']}/{a['rounds']}",f"{a['seconds']:.0f}",f"{a['valid']:.3f}",results[s]['choice']['both'],results[s]['choice']['lo']])
    intro=table(['划分','最佳/总轮','训练秒','验证 MRR','双支系数','单低通系数'],meta)
    (out/'additional.md').write_text('# 补充实验 A\n\n'+intro+'\n\n相同打分方式比较 D-raw 与 A-raw，wrong 仅在推断时错配外域用户。A-val 与 A-low 使用各自验证集所选系数，A-one 统一为 1。下表前四列为 MRR，均值为 MRR / HR@10 / NDCG@10。\n\n'+table(['方法',*map(str,splits),'全部','仅新增'],rows)+'\n',encoding='utf8')
