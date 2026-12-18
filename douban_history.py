"""Restore capped in-catalog positives only, retaining the exact Douban evaluation panels."""
import douban_choice as exp
from pathlib import Path
import json,hashlib,shutil,numpy as np
exp.base=Path('private/bmm-history').resolve()
exp.code=exp.base/'src'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def prepare():
    raw=exp.old/'private'
    uid=np.load(raw/'user_map.npy')
    exp.prepare()
    result={}
    for j,d in enumerate(exp.dom):
        f=exp.code/'data'/(d+'_BMM')
        initial=exp.old/'work'/'data'/f.name
        # Keep the old caches separate. None of these files describe the denser graph.
        (f/'prep_data').rename(f/'capped_cache')
        (f/'prep_data').mkdir()
        items=np.load(raw/(d+'_items.npy'))
        a=np.load(raw/(d+'.npy'),mmap_mode='r')
        a=a[np.isin(a[:,0],uid)&np.isin(a[:,1],items)]
        u=np.searchsorted(uid,a[:,0])
        i=np.searchsorted(items,a[:,1])
        seen=np.zeros((len(uid),len(items)),bool)
        seen[u,i]=True
        pos=np.zeros_like(seen)
        good=a[:,2]>=3
        pos[u[good],i[good]]=True
        old=np.loadtxt(f/'train_data.txt',dtype=int)
        assert pos[tuple(old.T)].all()
        pos[tuple(old.T)]=False
        for split in ['valid','test']:
            users,targets=np.loadtxt(f/(split+'_data.txt'),dtype=int).T
            assert pos[users,targets].all()
            pos[users,targets]=False
            assert not seen[users[:,None],np.load(f/(split+'_neg.npy'))].any()
        extra=np.argwhere(pos)
        rng=np.random.default_rng(942+j)
        # Keep original 99 negatives and sampled other user for each original interaction.
        neg=np.vstack([np.load(f/'train_neg.npy'),np.zeros((len(extra),99),np.int32)])
        for k in np.unique(extra[:,0]):
            lo,hi=np.searchsorted(extra[:,0],[k,k+1])
            pool=np.flatnonzero(~seen[k])
            # Rejection of repeated indices makes each row a uniform sample without replacement.
            z=rng.integers(len(pool),size=(hi-lo,99))
            while True:
                idx=np.argsort(z,axis=1)
                rr,cc=np.where(np.diff(np.take_along_axis(z,idx,axis=1),axis=1)==0)
                if not len(rr):break
                z[rr,idx[rr,cc+1]]=rng.integers(len(pool),size=len(rr))
            neg[len(old)+lo:len(old)+hi]=pool[z]
        other=rng.integers(0,len(uid)-1,size=len(extra),dtype=np.int32)
        other=np.concatenate([np.load(f/'other.npy'),other+(other>=extra[:,0])])
        train=np.vstack([old,extra])
        assert not seen[train[:,0,None],neg].any() and not (train[:,0]==other).any()
        np.savetxt(f/'train_data.txt',train,fmt='%d',delimiter='\t')
        np.save(f/'train_neg.npy',neg)
        np.save(f/'other.npy',other)
        for mode in ['valid','test']:
            for suffix in ['_data.txt','_neg.npy']:
                assert sha(f/(mode+suffix))==sha(initial/(mode+suffix))
        result[d]=dict(original=len(old),restored=len(extra),total=len(train),files={p.name:sha(p) for p in f.iterdir() if p.is_file()})
        print(d,len(train),flush=True)
    # Same FP32 operators. Store highly populated HCDR matrices as dense tensors on GPU.
    p=exp.code/'main.py'
    s=p.read_text(encoding='utf8')
    mark='    n_clients = len(args.domains)'
    assert s.count(mark)==1
    p.write_text(s.replace(mark,'''    if args.method=="FedHCDR":
        for seq in [UU_adjs,VV_adjs,perturb_UU_adjs]:
            for j,g in enumerate(seq):
                if g.is_sparse and g._nnz()>0.12*g.numel():
                    seq[j]=g.to_dense()
        torch.cuda.empty_cache()
'''+mark),encoding='utf8')
    for p in (exp.code/'models/hl_filter').glob('*.py'):
        s=p.read_text(encoding='utf8')
        if 'torch.spmm(' in s:p.write_text(s.replace('torch.spmm(','torch.mm('),encoding='utf8')
    (exp.report/'restore.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    import sys
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1] in ('run','mf'):
        arms=['FedMF','LocalMF']
        if sys.argv[1]=='run':arms=['FedHCDR','LocalHCDR','FedGNN','LocalGNN']+arms
        for arm in arms:
            exp.one(arm,'original',42)

