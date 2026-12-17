"""Training-only domain-local item cosine. Reuse panels and account bootstrap without training."""
from pathlib import Path
import json,sys,numpy as np
from scipy.sparse import csr_matrix,diags

def rank(folder,j):
    def read(mode):
        return [list(map(int,s.split()[1:])) for s in (folder/f'{mode}_data.txt').read_text().splitlines()]
    n=int((folder/'num_items.txt').read_text())
    def sparse(rows):
        cols=np.concatenate(rows)
        offsets=np.cumsum([0]+list(map(len,rows)))
        return csr_matrix((np.ones(len(cols)),cols,offsets),shape=(len(rows),n))
    train=sparse(read('train'))
    norm=diags(1/np.sqrt(train.getnnz(axis=0)))
    sim=norm@(train.T@train)@norm
    sim.setdiag(0)
    rows=read('test')
    history=sparse([r[:-1] for r in rows])
    candidates=np.column_stack(([r[-1] for r in rows],np.load(folder/'test_neg.npy')))
    tie=np.random.default_rng(420+j).permutation(n)
    result=[]
    for s in range(0,len(rows),128):
        c=candidates[s:s+128]
        scores=np.take_along_axis((history[s:s+128]@sim).toarray(),c,axis=1)
        equal=scores==scores[:,0,None]
        result.extend(1+np.sum((scores>scores[:,0,None])|(equal&(tie[c]>tie[c[:,0,None]])),axis=1))
    return np.asarray(result)
if __name__=='__main__':
    for source,domains in [('douban-seq',['Book','Movie','Music']),('shop-seq',['Electronics','Appliances','Computers'])]:
        for j,d in enumerate(domains):
            r=rank(Path('private')/source/d,j)
            print(d,len(r),np.round(np.mean([1/r,r<=10,(r<=10)/np.log2(1+r)],axis=1)*100,3))
