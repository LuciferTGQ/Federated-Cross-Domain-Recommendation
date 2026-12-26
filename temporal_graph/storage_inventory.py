"""Pre-cleanup inventory and evidence snapshot, with no deletion functionality.
Run once from the experiment root. Writes only under private/storage_6c79558.
"""
import csv,json,os,shutil,datetime,stat
from pathlib import Path
import numpy as np
base=Path('private').resolve(strict=True)
assert base.parent==Path.cwd().resolve() and base.name=='private' and base.drive=='G:'
store=base/'storage_6c79558';store.mkdir(exist_ok=True)
domains=['CDs_and_Vinyl','Movies_and_TV','Books']
seeds=[42,2026,2027];plan=[]
def record(file,group,cmd,why):
    name=file.relative_to(base)
    if not file.exists():return
    assert file.resolve(strict=True)==file
    for v in [file,*file.parents]:
        if v==base.parent:break
        assert not v.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
    assert file.is_file() and file.stat().st_nlink==1
    plan.append([name.as_posix(),file.stat().st_size,file.stat().st_mtime_ns,group,cmd,why])
def needed(*files):
    return all(f.is_file() and f.stat().st_size>0 for f in files)
def stability():
    # Historical validation had no complete per-account replay for all seeds.
    for d in domains:
        before=base/'personal'/'expanded'
        comp=base/'stability'/'expanded'
        q=np.load(before/(d+'3')/'q.npz')
        gid=np.load(comp/'profiles'/(d+'3.npz'))['gid'][q['ids']]
        y=q['c'][:,0];C=q['c']
        src=base/'relations'/'expanded'/(d+'3')
        assert needed(src/'rolling.npy',src/'valid_full.npy',before/(d+'5')/'time.npy')
        for s in seeds:
            fold=comp/str(s)
            file=fold/(d+'3.npy')
            if not file.exists():continue
            ref=store/f'valid_{s}_{d}.npz'
            if not ref.exists():
                panel=np.load(file,mmap_mode='r')
                assert panel.shape[0]==len(y)
                full=[];sample=[];ids=np.arange(panel.shape[1])
                for a in range(0,len(y),96):
                    sl=slice(a,a+96);v=panel[sl];X=C[sl];Y=y[sl,None]
                    small=np.take_along_axis(v,X,1);target=small[:,0,None]
                    assert np.isfinite(target).all()
                    full.extend(1+((v>target)|((v==target)&(ids<Y))).sum(1))
                    sample.extend(1+((small>target)|((small==target)&(X<Y))).sum(1))
                np.savez(ref,uid=gid,row=q['ids'],target=y,catalog=full,sampled=sample)
                del v,panel
            assert len(np.load(ref)['catalog'])==len(y)
            if not needed(base/'relations'/'expanded'/f'recent_silent_{s}'/'best.pt',
                          Path('temporal_graph/relations')/f'expanded_recent_silent_{s}_rolling.json',
                          *[fold/f'{d}_{k}.npz' for k in ['policy','residual','peer']],
                          *[before/str(s)/f'anch{j}.npz' for j in [4,5]]):continue
            for j in (3,4,5):
                if j>3:
                    with np.load(fold/f'{d}_policy.npz') as old:
                        assert len(old[f'{j}/id'])==old[f'{j}/base'].shape[-1]
                record(fold/f'{d}{j}.npy','expanded',f'python temporal_graph/shift_cache.py expanded:{s}',
                    '旧扩目录全评分。当前分支不读。保留历史校准、原权重、统计读出、查询及三期排名。')
            print('preserved',s,d,len(y),flush=True)
def renew():
    for y in [2016,2017,2018]:
        for d in domains:
            h=base/'renew'/'history'/str(y)/d
            z=base/'renew'/'frames'/str(y)/d
            assert needed(h/'prior.npz',z/'data.npz',z/'catalog')
            with np.load(z/'data.npz') as v:q=np.flatnonzero(v['y']>=0)
            assert np.array_equal(q,np.load(h/'prior.npz')['q'])
            for s in seeds:
                k=base/'renew'/'train'/str(s)/str(y)/d
                bias=base/'renew'/'rank' if s==42 else base/'credit'/'rank'/str(s)
                rank=bias/str(y)/d/'local.npz'
                done=json.loads((k/'done.json').read_text())
                assert [done['seed'],done['year'],done['d'],done['epochs']]==[s,y,d,8]
                assert needed(k/'last.pt',k/'votes1.npz',k/'votes2.npz',bias/(d+'.json'),rank,
                          base/'trust'/'input'/f'amazon_{d}_{s}_{y-2013}.npz')
                with np.load(rank) as m:
                    assert np.array_equal(q,m['q']) and np.array_equal(m['native'][0],np.load(k/'raw.npy'))
                assert np.array_equal(q,np.load(k/'query.npz')['q'])
                record(k/'logits.npy','logits',f'python temporal_graph/renew_restore.py {y} {d} {s} --logits-only',
                   '旧全目录浮点分。现有 trust 输入与逐查询排名齐备。保留八轮模型、优化器、随机状态、中心、校准器与查询键。')
            for name in ['knn','forward']:
                record(h/(name+'.npy'),'history',f'python temporal_graph/renew_restore.py {y} {d}',
                    '旧全目录统计分。当前从前缀分块计算，旧评估已归档。保留前缀、划分与 prior。')
def bridge():
    for t,ds in [('amazon',domains),('douban',['Book','Movie','Music'])]:
        for d in ds:
            for s in seeds:
                for a in ['local','real','wrong','hybrid','hybridWrong']:
                    k=base/'bridge'/'models'/t/d/str(s)/a
                    done=json.loads((k/'done.json').read_text())
                    assert [done['data'],done['domain'],done['seed'],done['arm'],done['epochs'],len(done['logs'])]==[t,d,s,a,2,2]
                    assert needed(k/'model.pt')
                    record(k/'epoch.pt','bridge',f'python temporal_graph/bridge_recover.py {t} {d} {s} {a}',
                       '已完成两轮，首轮临时续训点被最终权重取代。保留 model.pt、两轮记录、源模型和图。')
if __name__=='__main__':
    file=store/'proposed.csv'
    assert not file.exists()
    renew();bridge();stability()
    with file.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['path','bytes','mtime_ns','group','regenerate','reason']);w.writerows(plan)
    stats={'when':datetime.datetime.now().isoformat(),'root':str(base),'free':shutil.disk_usage(base).free,
           'planned':sum(x[1] for x in plan),'groups':{k:sum(x[1] for x in plan if x[3]==k) for k in sorted(set(x[3] for x in plan))}}
    (store/'before.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False),encoding='utf8')
    print('proposed',len(plan),stats['groups'])
