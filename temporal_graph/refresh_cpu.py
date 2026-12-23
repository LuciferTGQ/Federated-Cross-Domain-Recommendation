"""Replay the three frozen neural encoders once, without reserving the GPU."""
import gc, time
import hcdr_seq as h
from hcdr_seq import torch,np,root,out,dom,records,pad_sequence,SimpleNamespace
torch.set_num_threads(2)
h.args.cuda=False
work=out/'refresh'
work.mkdir(exist_ok=True)
seeds=[42,2026,2027]
def neighbors(a):
    ptr,idx,val=[t.numpy() for t in (a.crow_indices(),a.col_indices(),a.values())]
    ids=np.zeros((a.size(0)+1,128),np.int32)
    w=np.zeros_like(ids,dtype='f')
    for k,(i,j) in enumerate(zip(ptr,ptr[1:])):
        pos=np.flatnonzero((idx[i:j]!=k)&(val[i:j]>0))+i
        if len(pos)>128:pos=pos[np.argsort(-val[pos],kind='stable')[:128]]
        ids[k,:len(pos)]=idx[pos];w[k,:len(pos)]=val[pos]
    return torch.from_numpy(ids),torch.from_numpy(w)
@torch.inference_mode()
def export(d):
    start=time.time()
    a,v,r,mask=torch.load(out/'sorted_graph'/f'{d}3.pt',weights_only=True,map_location='cpu',mmap=True)
    users={q[0]:i for i,q in enumerate(records(d,'train'))}
    b=SimpleNamespace(n=v.size(0),gids=users,lookup=[None,None,None,neighbors(v)])
    frame=((a,a),(v,v),r,mask,None)
    m=h.SeqHCDR(b,'stream').eval()
    for seed in seeds:
        tag='localStream' if h.amazon else 'silent'
        parent=(out if seed==42 else out/'route/models') if h.amazon else out/'transfer'
        p=parent/(tag+str(seed))
        m.load_state_dict(torch.load(p/'best.pt',weights_only=True,map_location='cpu',mmap=True)[dom.index(d)])
        enc=m.encode(frame)
        for part in ['valid','test']:
            dest=work/f'{d}_{seed}_{part}.npy'
            if dest.exists():continue
            rows=records(d,part)
            arr=np.lib.format.open_memmap(dest.with_suffix('.part'),mode='w+',dtype='f',shape=(len(rows),b.n))
            for i in range(0,len(rows),128):
                q=rows[i:i+128]
                x=pad_sequence([torch.tensor(e[1:-1]) for e in q],batch_first=True,padding_value=b.n)
                u=torch.tensor([users[e[0]] for e in q])
                z=m.predict(x,u,enc)
                arr[i:i+len(q)]=m.logits(z,x,torch.arange(len(q)),(x<b.n).sum(1)-1,3).numpy()
            del arr
            dest.with_suffix('.part').replace(dest)
        # Match the previously archived GPU panel with the CPU evaluation.
        raw=np.load(work/f'{d}_{seed}_test.npy',mmap_mode='r')
        c=np.column_stack(([q[-1] for q in records(d,'test')],np.load(root/d/'test_neg.npy')))
        actual=np.take_along_axis(raw,c,axis=1)
        old=np.load(p/'test.npz')[d]
        eq=np.mean((actual[:,1:]>actual[:,:1]).sum(1)==(old[:,1:]>old[:,:1]).sum(1))
        print(d,seed,'rank agreement',round(eq,6),'sec',round(time.time()-start,1),flush=True)
        del enc,raw,actual,c,old
if __name__=='__main__':
    for d in dom:export(d);gc.collect()
