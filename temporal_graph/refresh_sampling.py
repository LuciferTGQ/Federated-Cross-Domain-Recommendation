"""Analytic expected reciprocal rank under 999 uniform full-pool negatives, no tie credit change."""
from refresh_equal import *
from scipy.stats import hypergeom
def expectation(rank,pool):
    # X~Hypergeom(N=pool-1, K=rank-1, n=999). The identity
    # C(K,x)/(1+x)=C(K+1,x+1)/(K+1) gives E[1/(1+X)].
    return (100*pool/(1000*rank))*hypergeom.sf(0,pool,rank,1000)
def panel_stats():
    methods=['local','previous','catalog','screen','agree','hold']
    report={}
    for d in dom:
        a=dict(np.load(work/f'{d}_test_transfer.npz'))
        a.update(dict(np.load(work/f'{d}_test_agree.npz')))
        n=int((root/d/'num_items.txt').read_text())
        pool=np.array([n-len(q[1:-1]) for q in read(d,'test')])[None,:]
        report[d]={}
        for method in methods:
            x=a[method]
            excl=expectation(x[1],pool)
            report[d][method]=np.stack([(100/x[0]).mean(1),excl.mean(1),(100/x[1]).mean(1)]).tolist()
    macro={k:np.mean([np.array(report[d][k]) for d in dom],axis=0).tolist() for k in methods}
    report['macro']=macro
    report['metrics']=['fixed sampled MRR','expected MRR (999 from full eligible pool)','full MRR']
    for k,v in macro.items():print(corp,k,np.round(np.mean(v,1),5),flush=True)
    (dest/(corp+'_sample_expectation.json')).write_text(json.dumps(report,indent=1))
if __name__=='__main__':panel_stats()
