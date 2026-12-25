"""Matched time/adapter replay of existing Douban checkpoints. No refitting of the encoders."""
from collections import defaultdict
from shift_results import *
def check(tag):
    ds=domains(tag)
    for d in ds:
        path=Path('private/douban-seq')/d
        u=[int(l.split()[0]) for l in (path/'train_data.txt').read_text().splitlines()]
        r=[list(map(int,l.split())) for l in (path/'test_data.txt').read_text().splitlines()]
        z=np.load(path/'test_neg.npy')
        q=np.load(source/tag/(d+'4')/'q.npz')
        assert np.array_equal(q['c'][:,1:],z) and np.array_equal(q['c'][:,0],[x[-1] for x in r])
        assert np.array_equal(np.asarray(u)[q['ids']],[x[0] for x in r])
        assert all(x[1:-1]==v[:len(x)-2].tolist() for x,v in zip(r,q['x']))
def group():
    tag='douban';check(tag)
    ds=domains(tag);table=[];stats={}
    for j in ['4','5']:
        ms=['FedDCSR','FairFRL','LocalDCSR','SeqHCDR']
        data=defaultdict(list);ids=[]
        for d in ds:
            vals=defaultdict(list)
            for s in seeds:
                home=root/tag/str(s)
                with np.load(home/f'{d}_residual.npz') as a:
                    u=a[j+'/id']
                    for k,name in [('base','rolling'),('local','local'),('joint','joint')]:
                        vals['SeqHCDR.'+name].append(metrics(a[j+'/'+k]))
                for m in ms[:-1]:
                    file=home/(m+'_reference.npz')
                    if not file.exists() and 'quick' in sys.argv:continue
                    with np.load(file) as z:
                        for k in ['native','rolling','local','joint']:
                            vals[m+'.'+k].append(metrics(z[f'{j}/{d}/{k}']))
            ids.append(u)
            for k,v in vals.items():
                if len(v)==len(seeds):data[k].append(np.stack(v))
        data={k:v for k,v in data.items() if len(v)==3}
        print(j)
        for k,r in data.items():
            macro=np.stack([v.mean(2) for v in r]).mean(0)
            print(k,np.round(macro.mean(0).ravel(),4))
            for d,z in list(zip(ds,[v.mean(2) for v in r]))+[('macro',macro)]:
                for s,value in list(zip(seeds,z))+[('mean',z.mean(0))]:
                    for protocol,row in zip(['sample','catalog'],value):table.append([j,k,d,s,protocol,*row])
        if 'quick' in sys.argv:continue
        stats[j]={}
        for ix,name in enumerate(['MRR','HR','NDCG']):
            p={}
            for m in ms[:-1]:
                for k in ['rolling','local','joint']:
                    p[m+'.'+k]=tuple([u.mean(0)[:,:,ix] for u in data[model+'.'+k]] for model in ['SeqHCDR',m])
            stats[j][name]=estimate(p,ids,[np.ones(len(u),bool) for u in ids])
    if 'quick' in sys.argv:return
    with (meta/'douban_reference.csv').open('w',newline='') as file:
        w=csv.writer(file);w.writerow(['window','model','domain','seed','ranking','MRR','HR@10','NDCG@10']);w.writerows(table)
    (meta/'douban_reference.json').write_text(json.dumps(stats,indent=1))
if __name__=='__main__':group()
