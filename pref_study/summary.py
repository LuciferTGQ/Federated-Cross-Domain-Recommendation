"""Matched comparisons. Primary: validation weight from the no-profile condition.
Secondary: re-select that single weight in the presence of the profile."""
from eval_runs import *
def joint(scene,s,k):
    path=home/scene/str(s)/'scores'
    curves=[]
    for d in ds[scene]:
        _,_,base,e=panels(scene,s,d,'valid')
        h=get(path,f'{k}-{d}-valid')
        curves.append([metric(base+t*h+e).mean(0) for t in grid])
    avg=np.mean(curves,axis=0)
    c=grid[np.argmax(avg[:,0])]
    record=dict(c=c,curve=rnd(avg))
    for part in (['test','clean'] if scene=='FKCB' else ['test']):
        y=[]
        for d in ds[scene]:
            _,_,base,e=panels(scene,s,d,part)
            h=get(path,f'{k}-{d}-{part}')
            y.append(metric(base+c*h+e))
        record[part]=dict(avg=rnd(np.mean(y,axis=(0,1))),domains=rnd(np.mean(y,axis=1)))
        np.save(path/f'{k}-joint-{part}.npy',np.stack(y))
    write(out/f'joint-{scene}-{s}-{k}.json',record)
    return record
def summaries(scene,seeds,kinds,part):
    arrays={}
    for k in kinds:
        for s in seeds:
            path=home/scene/str(s)/'scores'
            with np.load(path/f'{k}-{part}.npz') as z:
                for key in z.files:
                    arrays.setdefault(k+'_'+key,[]).append(z[key])
            arrays.setdefault(k+'_joint',[]).append(get(path,f'{k}-joint-{part}'))
    a={k:np.stack(y) for k,y in arrays.items()}
    scores={k:dict(avg=rnd(v.mean((0,1,2))),per_run=rnd(v.mean((1,2))),domains=rnd(v.mean((0,2)))) for k,v in a.items()}
    n=a['D_raw'].shape[2]
    draw=np.random.default_rng(413).multinomial(n,np.full(n,1/n),size=3000)/n
    gaps={}
    def add(key,diff):
        z=diff.mean((0,1))
        gaps[key]=dict(avg=rnd(z.mean(0)),per_run=rnd(diff.mean((1,2))),domains=rnd(diff.mean((0,2))),paired95=rnd(np.quantile(draw@z,[.025,.975],axis=0)))
    for k in kinds:
        for r in ['cal','one']:
            add(k+'_'+r+'P - '+k+'_'+r,a[k+'_'+r+'P']-a[k+'_'+r])
        add(k+'_cal - base',a[k+'_cal']-a['D_base'])
        add(k+'_calP - baseP',a[k+'_calP']-a['D_baseP'])
    for l,r in [('A','D'),('A','S'),('A','T'),('T','D'),('S','T'),('E','D'),('A','E'),('A','W'),('T','W'),('H','E'),('H','A'),('W','D'),('F','D'),('A','F'),('T','F')]:
        if l not in kinds or r not in kinds:continue
        for name in ['raw','cal','calP','one','oneP','joint']:
            add(l+' - '+r+' '+name,a[l+'_'+name]-a[r+'_'+name])
        add('interaction: '+l+' vs '+r,(a[l+'_calP']-a[l+'_cal'])-(a[r+'_calP']-a[r+'_cal']))
    return dict(seeds=seeds,domains=ds[scene],scores=scores,gaps=gaps)
def fmt(a):return ' / '.join(f'{x:.3f}' for x in a)
def output(scene,seeds,kinds,label):
    lines=['# '+label,'','模型选择只看验证宏 MRR，列内等权平均领域与运行。raw 为共现与网络，cal 为本地校准与网络，calP 加原收缩画像。joint 固定画像后再用验证集选择神经项系数。E、F、H 时间只计续训。','','|运行|版本|最佳轮/总轮|耗时分|验证 raw|无画像 c|带画像重选 c|','|---|---|---|---|---|---|---|']
    for s in seeds:
        for k in kinds:
            b=read(out/f'{scene}-{s}-{k}.json')
            j=read(out/f'joint-{scene}-{s}-{k}.json')
            rec=b['training']
            lines.append(f"|{s}|{k}|{rec['best']}/{rec['rounds']}|{rec['seconds']/60:.1f}|{rec['valid']:.3f}|{b['c']}|{j['c']}|")
    result={}
    for part in (['test','clean'] if scene=='FKCB' else ['test']):
        results=result[part]=summaries(scene,seeds,kinds,part)
        v=results['scores']
        lines+=['','## '+part,'','MRR / HR@10 / NDCG@10 乘 100。无网络本地对照 '+fmt(v['D_base']['avg'])+'，仅加画像 '+fmt(v['D_baseP']['avg'])+'。','','|版本|raw|cal|calP|joint|','|---|---|---|---|---|']
        for k in kinds:lines.append('|'+k+'|'+'|'.join(fmt(v[k+'_'+r]['avg']) for r in ['raw','cal','calP','joint'])+'|')
        lines+=['','|比较|平均差|各运行 MRR 差|账号配对 MRR 区间|','|---|---|---|---|']
        for k,g in results['gaps'].items():
            if (' one' in k or '_one' in k or 'base' in k):continue
            lines.append('|'+k+'|'+fmt(g['avg'])+'|'+fmt([x[0] for x in g['per_run']])+'|'+fmt([x[0] for x in g['paired95']])+'|')
    write(out/(label+'.json'),result)
    (out/(label+'.md')).write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':
    for task in sys.argv[1:]:
        if ':' in task:
            scene,runs,kinds,label=task.split(':')
            output(scene,list(map(int,runs.split(','))),list(kinds),label)
        else:
            scene,s,k=task.split('-')
            s=int(s)
            if not (out/(task+'.json')).exists():raise FileNotFoundError(task)
            if not (out/('joint-'+task+'.json')).exists():
                print(task,'c joint',joint(scene,s,k)['c'],flush=True)
