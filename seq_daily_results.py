"""Per-domain ranking, equal-domain averages and paired user bootstrap on the frozen test set."""
import numpy as np,json,re
from pathlib import Path
from collections import Counter
import sys
shop='--shop' in sys.argv[1:]
bank='--bank' in sys.argv[1:]
D=['Loan','Account'] if bank else ['Electronics','Appliances','Computers'] if shop else ['Book','Movie','Music']
base=Path('private/bank-runs' if bank else 'private/shop-runs' if shop else 'private/daily')
out=Path('bank' if bank else 'shop' if shop else 'sequential')
def metrics(r):
    return 100*np.column_stack([1/r,r<=10,(r<=10)/np.log2(1+r)])
def fmt(a):return ' / '.join('%.3f'%z for z in a)
def scores(s):
    return {d:np.load(s/'src'/f'{d}-test.npy') for d in D}
def aggregate(arr):return np.mean([arr[d].mean(0) for d in D],axis=0)
def summarize(x):return {**{d:x[d].mean(0).tolist() for d in D},'avg':aggregate(x).tolist()}
users={}
methods={}
archive={}
pop={}
cos={}
if bank or shop:from seq_itemcos import rank
for j,d in enumerate(D):
    p=Path('private/bank-seq' if bank else 'private/shop-seq' if shop else 'private/douban-seq')/d
    u,i=np.array([(int(a[0]),int(a[-1])) for a in (l.split() for l in (p/'test_data.txt').read_text().splitlines())]).T
    users[d]=u
    freq=np.bincount([int(i) for l in (p/'train_data.txt').read_text().splitlines() for i in l.split()[1:]])
    c=np.load(p/'test_neg.npy')
    # Break exact frequency ties with a fixed candidate-independent permutation of the catalog.
    vals=freq+np.random.default_rng(420+j).random(len(freq))
    ranks=1+(vals[c]>vals[i,None]).sum(1)
    pop[d]=metrics(ranks)
    if bank or shop:cos[d]=metrics(rank(p,j))
methods['Popularity']=pop
archive['Popularity']=dict(test=summarize(pop))
if bank or shop:
    methods['ItemCosine']=cos
    archive['ItemCosine']=dict(test=summarize(cos))
for name in ['LocalSASRec','FedSASRec','FedContrastVAE','LocalDCSR','ParamsOnly','FedDCSR','FairFRL']:
    folder=base/name
    if not (folder/'run.json').exists():continue
    r=json.loads((folder/'run.json').read_text())
    if r['exit']:continue
    history=[]
    for line in next((folder/('src/log/domain_LA' if bank else 'src/log/domain_EAC' if shop else 'src/log/domain_BMM')).glob('*.log')).read_text(encoding='utf8').splitlines():
        if m:=re.search(r'Epoch\s*(\d+) Valid(?:ation)?:',line):
            history.append({'round':int(m[1])})
        elif 'Validation score increased.' in line:r['best']=history[-1]['round']
        elif '| Test:' in line or 'Epoch 0 Test:' in line:break
        elif history and '| MRR:' in line:history[-1]['valid_mrr']=float(line.split()[-1])
        elif history and ('| HR @1|5|10:' in line or '| HR @10:' in line):history[-1]['valid_hr10']=float(line.split()[-1])
        elif history and ('| NDCG @5|10:' in line or '| NDCG @10:' in line):history[-1]['valid_ndcg10']=float(line.split()[-1])
    r['history']=history
    x=scores(folder)
    assert all(x[d].shape==users[d].shape and np.all((x[d]>=1)&(x[d]<=1000)) for d in D)
    methods[name]={d:metrics(x[d]) for d in D}
    r['test']=summarize(methods[name])
    archive[name]=r
counts=json.loads((out/'data.json').read_text())['domains']
for z in archive.values():
    z['test']['WA']=np.average([z['test'][d] for d in D],axis=0,weights=[counts[d]['train'] for d in D]).tolist()
    z['test']['jain_mrr']=float(np.mean([z['test'][d][0] for d in D])**2/np.mean([z['test'][d][0]**2 for d in D]))
def bootstrap(a,b):
    # Sample unique accounts with replacement. The same multiplicity applies to every domain.
    allids=np.unique(np.concatenate(list(users.values())))
    idx=np.searchsorted(allids,np.concatenate(list(users.values())))
    weights=np.eye(len(D))[np.repeat(np.arange(len(D)),[len(users[d]) for d in D])]
    dif=np.concatenate([a[d]-b[d] for d in D])
    acc=np.zeros((len(allids),4*len(D)))
    np.add.at(acc,idx,(weights[:,:,None]*np.column_stack([dif,np.ones(len(idx))])[:,None,:]).reshape(-1,4*len(D)))
    rng=np.random.default_rng(42)
    draws=[]
    for _ in range(40):
        x=rng.integers(len(allids),size=(50,len(allids)))
        raw=acc[x].sum(1).reshape(-1,len(D),4)
        draws.append((raw[:,:,:3]/raw[:,:,3:]).mean(1))
    return np.stack((aggregate(a)-aggregate(b),*np.quantile(np.vstack(draws),[.025,.975],axis=0))).T
data=dict(columns=['MRR','HR10','NDCG10'],test_scale='percent',validation_scale='fraction',runs=archive,paired={})
md=['# 豆瓣三域时序推荐实测','',
'单次 seed 42。顺序为 MRR / HR@10 / NDCG@10，单位 %。各域等权。训练时间含验证测试，不用于比较算法理论复杂度。','',
'|模型|最佳轮 / 总轮|分钟|图书|电影|音乐|平均|','|---|---:|---:|---:|---:|---:|---:|']
for k,v in archive.items():
    row='—|—' if k in ('Popularity','ItemCosine') else f"{v['best']} / {len(v['history'])}|{v['seconds']/60:.1f}"
    md.append('|'+k+'|'+row+'|'+'|'.join(fmt(v['test'][d]) for d in D+['avg'])+'|')
md+=['','## 补充汇总','','WA 按各域原始训练序列数加权。Jain 指数按各域的 MRR 计算，越接近 1 表明域间越均衡，不能单独代表推荐效果。','',
'|模型|加权 MRR / HR@10 / NDCG@10|Jain 指数|','|---|---:|---:|']
for name,z in archive.items():
    md.append('|'+name+'|'+fmt(z['test']['WA'])+'|%.4f|'%z['test']['jain_mrr'])
md+=['','## 配对差异','',
'按原始用户 ID 联合抽样 2,000 次。每次重新计算各域均值再等权汇总。每格为前者减后者的百分点差值和 95% 百分位区间，仅描述本次模型与样本，不反映重训波动。','',
'|比较|MRR|HR@10|NDCG@10|','|---|---:|---:|---:|']
for a,b in [('FedDCSR','FedContrastVAE'),('FedDCSR','FedSASRec'),('FedDCSR','LocalDCSR'),('FedDCSR','ParamsOnly'),('ParamsOnly','LocalDCSR'),('FedSASRec','LocalSASRec'),('FairFRL','FedDCSR'),('FairFRL','FedContrastVAE'),('FairFRL','FedSASRec'),('FedDCSR','Popularity'),('FedDCSR','ItemCosine'),('FedDCSR','LocalSASRec')]:
    if a not in methods or b not in methods:continue
    vals=bootstrap(methods[a],methods[b])
    data['paired'][a+' - '+b]=vals.tolist()
    md.append('|'+a+' − '+b+'|'+'|'.join(f'{v:+.3f} [{lo:+.3f}, {hi:+.3f}]' for v,lo,hi in vals)+'|')
(out/'results.json').write_text(json.dumps(data,indent=2))
if shop:
    md[0]='# 商城三域时序推荐实测'
    md[4]=md[4].replace('图书|电影|音乐','电子产品|家电|电脑')
if bank:
    md[0]='# MYbank 贷款与账户时序推荐实测'
    md[4]=md[4].replace('图书|电影|音乐','贷款|账户')
    md[5]='|---|---:|---:|---:|---:|---:|'
(out/('双域实测.md' if bank else '商城逐域实测.md'  if shop else '豆瓣逐域实测.md')).write_text('\n'.join(md)+'\n',encoding='utf8')
print('\n'.join(md))
