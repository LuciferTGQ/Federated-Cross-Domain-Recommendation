"""Full and sampled metrics, matched seed deltas and account-cluster uncertainty."""
from shift_style import *
from relation_report import estimate
import csv
def summary(tag,kind='policy',interval=True):
    ds=domains(tag);data={};table=[];byseed={};stats={}
    for seed in seeds:
        home=root/tag/str(seed)
        for d in ds:
            file=home/f'{d}_{kind}.npz'
            if not file.exists():break
            with np.load(file) as rec:
                data[seed,d]={k:v for k,v in rec.items()}
        else:
            byseed[seed]=True
    keys=list(byseed)
    if not keys:return
    prefix=sorted({k.split('/')[0] for k in data[keys[0],ds[0]]})
    for j in prefix:
        models=[k.split('/')[-1] for k in data[keys[0],ds[0]] if k.startswith(j+'/') and k.split('/')[-1] not in ('gap','id','active','gate') and not k.endswith('_gate')]
        ids=[data[keys[0],d][j+'/id'] for d in ds]
        raw={};order=['sample','catalog']
        for k in models:
            raw[k]=[]
            for d in ds:
                z=np.stack([metrics(data[s,d][j+'/'+k]) for s in keys])
                raw[k].append(z)
                for s,v in list(zip(keys,z))+[('mean',z.mean(0))]:
                    for prot,r in zip(order,v.mean(1)):table.append([tag,j,d,k,s,prot,*r])
            macro=np.stack([r.mean(2) for r in raw[k]],0).mean(0)
            for s,v in list(zip(keys,macro))+[('mean',macro.mean(0))]:
                for prot,r in zip(order,v):table.append([tag,j,'macro',k,s,prot,*r])
        print(tag,keys,j,'MRR HR NDCG')
        means={k:np.stack([v.mean(2) for v in r]).mean(0) for k,r in raw.items()}
        for k,v in means.items():print(k,*np.round(v.mean(0)[1],5))
        if not interval:continue
        def describe(k,m):
            return [a.mean(0)[:,:,m] for a in raw[k]]
        contrasts=[('joint','local'),('joint','base'),('joint','swapped'),('local','base'),('joint','blind'),('joint','no_recent'),('peer','local'),('style','local')]
        if kind!='policy':contrasts=[(k,m) for k in models if k not in ('base','local','swapped') for m in ('base','local','swapped')]
        contrasts=[(k,m) for k,m in contrasts if k in raw and m in raw]
        stats[j]={'macro':{k:v.mean(0).tolist() for k,v in means.items()},'seed_delta':{k+'-'+m:(means[k][:,1]-means[m][:,1]).tolist() for k,m in contrasts}}
        for i,metric in enumerate(['mrr','hr','ndcg']):
            pairs={k+'-'+m:(describe(k,i),describe(m,i)) for k,m in contrasts}
            stats[j][metric]=estimate(pairs,ids,[np.ones(len(u),bool) for u in ids])
        seg={}
        for d,u in zip(ds,ids):
            di=ds.index(d);rec=data[keys[0],d]
            if j+'/active' not in rec:continue
            active=rec[j+'/active'];gap=rec[j+'/gap']
            groups={'all':np.ones(len(u),bool),'recent':active&(gap<=90),'older':active&(gap>90),'stale':active&(gap>365),'unpaired':~active}
            if j!='4' and '4/id' in rec:
                m=np.isin(u,rec['4/id'])
                groups.update(common=m,later_only=~m)
            seg[d]={}
            for name,ix in groups.items():
                if not ix.any():continue
                out={k:v[di][:,1,ix].mean((0,1)) for k,v in raw.items()}
                net=raw['joint'][di][:,1,ix]-raw['local'][di][:,1,ix] if 'joint' in raw else None
                seg[d][name]=dict(n=int(ix.sum()),median_gap=float(np.median(gap[ix])),
                  values={k:v.tolist() for k,v in out.items()})
                if net is not None:seg[d][name]['delta']=net.mean((0,1)).tolist()
            if j+'/joint_gate' in rec:
                g=rec[j+'/joint_gate']
                seg[d]['gate_active_quantiles']=np.quantile(g[g>0],[.1,.5,.9]).tolist()
        stats[j]['segments']=seg
    if interval:
        with (meta/f'{tag}_{kind}.csv').open('w',newline='') as file:
            w=csv.writer(file);w.writerow(['data','window','domain','model','seed','ranking','MRR','HR@10','NDCG@10']);w.writerows(table)
        (meta/f'{tag}_{kind}.json').write_text(json.dumps(stats,indent=1))
if __name__=='__main__':
    for tag in ('douban','expanded'):summary(tag,sys.argv[1] if len(sys.argv)>1 else 'policy','quick' not in sys.argv)
