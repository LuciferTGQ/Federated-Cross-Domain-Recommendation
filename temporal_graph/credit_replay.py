"""Re-fit coefficients only at the calibration origin, then use each new seed as it finishes.
No shared calibration labels between forecast periods. Read large arrays in bounded sequential slabs.
"""
import renew_eval as ev
import renew_transfer as rt
import credit_data as cd
import credit_null as cn
import time,json,sys,torch,gc
import numpy as np
def sample(v):
    # Same RNG stream and seen mask as renew_eval.sample, without random disk seeks.
    rng=np.random.default_rng(7309)
    cols=rng.integers(v.n,size=(len(v.q),513),dtype='i');cols[:,0]=v.y
    a,b=np.indices(cols.shape)
    while len(a):
        row=a.ravel();item=cols[a,b].ravel()
        seen=np.asarray(v.H[row,item]).ravel()>0
        bad=(seen|(v.y[row]==item))&(b.ravel()!=0)
        a,b=row[bad],b.ravel()[bad]
        cols[a,b]=rng.integers(v.n,size=len(a))
    def take(matrix):
        result=np.empty(cols.shape,'f')
        for i in range(0,len(cols),128):
            sl=slice(i,i+128)
            result[sl]=np.take_along_axis(np.array(matrix[sl]),cols[sl],1)
        return result[:,:,None]
    logits=take(v.L)-v.mu[cols,None]
    assert np.isfinite(logits).all()
    return np.concatenate([v.F[cols],take(v.K),take(v.D),logits],-1)
def process(seed,year,d):
    home=cd.select_seed(seed)
    folder=home/str(year)/d
    folder.mkdir(exist_ok=True,parents=True)
    if not (folder/'local.npz').exists():
        v=ev.arrays(year,d,seed)
        file=home/(d+'.json')
        cfg=json.loads(file.read_text()) if file.exists() else ev.calibrate(v,file)
        ev.evaluate(year,d,v,cfg,folder,seed)
        del v
    if year==2018:
        rt.run(d)
        for j in [3,4,5]:
            cd.prepare('amazon',d,seed,j)
            if j<5:cn.collect('amazon',d,seed,j)
    gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=False
    ev.sample=sample
    for seed in map(int,sys.argv[1:]):
        for y in [2016,2017,2018]:
            for d in ev.domains:
                start=time.time()
                path=ev.root/'train'/str(seed)/str(y)/d/'done.json'
                while not path.exists():
                    if time.time()-start>1200:raise TimeoutError(path)
                    time.sleep(8)
                process(seed,y,d)
                print('complete',seed,y,d,flush=True)
