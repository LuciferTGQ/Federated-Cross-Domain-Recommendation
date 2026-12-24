"""Inject history and transferred preferences before FedHCDR low-pass propagation."""
from relation_backbone import *
from relation_edges import data
from wide_train import csr
from hcdr_seq import Propagate

def align(b,hist,tag):
    ids,hs=hist[b.domain]
    assert np.array_equal(b.gids.cpu().numpy(),ids)
    b.tag=tag;b.h=hs
    b.evidence={}
    for j in (1,2,3):
        h=hs[j]
        assert np.array_equal(b.frames[j][3].cpu().numpy(),np.diff(h.indptr)>0)
        path=out/tag/(b.domain+str(j))
        info=json.loads((path/'edges.json').read_text())
        for name in info:
            a=np.load(path/(name+'ids.npz'))['a']
            k=sp.load_npz(path/(name+'.npz'))
            b.evidence[j,name]=(a,k)
def pairs(m):
    return csr(m),csr(m.T)
def transform(b,j,wrong):
    """No self edges. A shuffle changes both endpoints within equal source length."""
    path=out/b.tag/(b.domain+str(j));n=len(b.gids);total=0
    for (cut,s),(a,k) in b.evidence.items():
        if cut!=j:continue
        if wrong:
            ix=np.load(path/(s+'ids.npz'))['p'];k=k[ix][:,ix]
        w=sp.diags(1/(.12+k.sum(1).A1))@k
        w=w.tocoo();total=total+sp.csr_matrix((w.data,(a[w.row],a[w.col])),shape=(n,n))
    return total.tocsr()
def bind(m,b,mode):
    # Keep the original random-walk projection and add a direction with
    # comparable scale. Every gradient remains on the receiving client.
    which=mode.split('_')[0]
    lookup={}
    for j in (1,2,3):
        active=b.frames[j][3]
        local=pairs(b.h[j])
        edge=None;conf=None
        if which in ('linked','shuffled'):
            k=transform(b,j,which=='shuffled')
            edge=pairs(k);conf=gpu(np.minimum(1,k.sum(1).A1)[:,None])
        lookup[b.frames[j][2].data_ptr()]=(local,edge,conf,active)
    def augment(module,inputs,raw):
        local,edge,conf,mask=lookup[inputs[0].data_ptr()]
        v=m.enc.lo_model.item_emb_s.weight
        own=F.normalize(Propagate.apply(v,local),dim=1)
        result=raw+2*own
        if edge is not None:
            z=Propagate.apply(own,edge)
            # Avoid zero-row gradients: conf is zero for non-overlap.
            result=result+conf*F.normalize(z,dim=1,eps=1e-5)
        return result
    m.enc.lo_model.user_emb_rw.register_forward_hook(augment)
    return m
def create(b,mode,big):
    m=make(b,mode,big)
    if mode.split('_')[0] in ('own','linked','shuffled','distill','scramble','uniform'):bind(m,b,mode)
    return m
def ready(big):
    bs,total=prepare(big);hist=data(big)
    for b in bs:align(b,hist,'expanded' if big else 'douban')
    return bs,total
if __name__=='__main__':
    big=sys.argv[1]=='expanded'
    bs,total=ready(big)
    for seed in map(int,sys.argv[2].split(',')):
        for mode in sys.argv[3:]:
            train(bs,total,mode,seed,big,create)
            gc.collect()
