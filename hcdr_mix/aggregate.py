"""Three seed paired estimates. No fitting here except the fixed validation fallback rule."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()))
from choice_results import metrics
seeds=[42,2026,2027]
def rnd(a):
    return np.asarray(a).round(6).tolist()
def report(scene,domains):
    root=Path('private/hcdr-v2'+('-fkcb' if scene=='FKCB' else ''))
    def read(folder,name,split='test'):
        return np.stack([np.load(root/folder.format(s=s)/(split+'-'+name+'.npy')) for s in seeds])
    mask='masked-D-{s}-{s}'
    res='residual-{s}'
    arr={'D':np.stack([np.stack([metrics(np.load(root/f'D-original-{s}'/'log'/(d+'-ranks.npy')).ravel()) for d in domains]) for s in seeds]),
         'itemcos':read('control','D')}
    seen=[]
    for d in domains:
        path=root/'src'/'data'/(d+'_'+scene)
        train=set(map(tuple,np.loadtxt(path/'train_data.txt',dtype=int)))
        test=np.loadtxt(path/'test_data.txt',dtype=int)
        assert np.array_equal(test[:,0],np.arange(len(test)))
        seen.append(np.array([tuple(x) in train for x in test]))
    seen=np.stack(seen)
    for mode in ['local','domain','personal','equal','graph','encoder','shuffled']:
        for prefix in ['joint_','tuned_','']:
            arr[prefix+mode]=read(mask,prefix+mode)
    for mode in ['reference','local_adjust','domain','personal','graph','encoder','equal','shuffled','fixed_shuffle','domain_sources_only','personal_sources_only']:
        arr['r_'+mode]=read(res,mode)
    # Deploy an adjustment to a target only if its own validation MRR exceeds the reference.
    # This is a post-hoc research comparison, not independent confirmation.
    v=read(res,'reference','valid').mean(2)[:,:,0]
    switches={}
    for mode in ['domain','personal','equal','local_adjust']:
        diff=read(res,mode,'valid').mean(2)[:,:,0]-v
        switches[mode]=rnd(diff)
        arr['gate_'+mode]=np.where((diff>0)[:,:,None,None],arr['r_'+mode],arr['r_reference'])
    for mode in ['domain','equal','personal','shuffled','graph','encoder']:
        folder='conditional-{s}'
        name='cond_'+mode
        arr[name]=read(folder,mode)
        diff=read(folder,mode,'valid').mean(2)[:,:,0]-v
        switches[name]=rnd(diff)
        arr['gate_'+name]=np.where((diff>0)[:,:,None,None],arr[name],arr['r_reference'])
    values={}
    for name,a in arr.items():
        means=a.mean((1,2))
        unseen=np.stack([a[:,i,~flag,:].mean(1) for i,flag in enumerate(seen)],axis=1)
        values[name]=dict(mean=rnd(means.mean(0)),sd=rnd(means.std(0,ddof=1)),seeds=rnd(means),
            domains=rnd(a.mean((0,2))),unseen_macro=rnd(unseen.mean((0,1))),unseen_domains=rnd(unseen.mean(0)))
    n=seen.shape[1]
    rng=np.random.default_rng(42)
    boot=np.stack([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(2000)])/n
    paired={}
    for lhs,rhs in [
        ('joint_domain','joint_equal'),('joint_personal','joint_domain'),('joint_personal','joint_shuffled'),
        ('joint_personal','tuned_local'),('joint_personal','joint_graph'),('joint_domain','D'),
        ('r_domain','r_reference'),('r_domain','r_local_adjust'),('r_domain','r_domain_sources_only'),
        ('r_domain','r_graph'),('r_domain','r_equal'),('r_domain','r_shuffled'),('r_domain','r_fixed_shuffle'),
        ('r_personal','r_domain'),('gate_domain','r_reference'),('gate_domain','gate_equal'),
        ('gate_domain','gate_personal'),('gate_domain','gate_local_adjust'),('gate_domain','D'),
        ('gate_domain','itemcos'),('cond_domain','r_reference'),('cond_domain','cond_shuffled'),
        ('gate_cond_domain','r_reference'),('gate_cond_domain','gate_cond_equal'),
        ('gate_cond_domain','gate_cond_shuffled'),('gate_cond_domain','gate_cond_graph'),
        ('gate_cond_personal','gate_cond_domain') ]:
        a=arr[lhs]-arr[rhs]
        users=a.mean((0,1))
        paired[lhs+' vs '+rhs]=dict(delta=rnd(users.mean(0)),by_seed=rnd(a.mean((1,2))),
            conditional_ci95=rnd(np.quantile(boot@users,[.025,.975],axis=0)))
    return dict(domains=domains,train_seen_count=seen.sum(1).tolist(),users=n,validation_deltas=switches,
                scores=values,paired=paired)
if __name__=='__main__':
    data=dict(seeds=seeds,metrics=['MRR','HR@10','NDCG@10'],units='percent',
              BMM=report('BMM',['Book','Movie','Music']),FKCB=report('FKCB',['Food','Kitchen','Clothing','Beauty']))
    Path('hcdr_mix/seeds.json').write_text(json.dumps(data,ensure_ascii=False,indent=1),encoding='utf8')
    for scene in ['BMM','FKCB']:
        x=data[scene]
        print(scene,x['train_seen_count'])
        for name in ['itemcos','D','joint_domain','joint_personal','r_reference','r_local_adjust','r_domain','gate_domain','gate_equal','gate_local_adjust','gate_personal','cond_domain','gate_cond_domain','gate_cond_equal','gate_cond_shuffled']:
            z=x['scores'][name]
            print(name,np.round(z['mean'],3),'unseen',round(z['unseen_macro'][0],3),'domains',np.array(z['domains'])[:,0].round(3))
