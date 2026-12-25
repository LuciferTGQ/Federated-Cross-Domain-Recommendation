"""Freeze local retrieval. No held-out target or candidate list enters head retrieval."""
from shift_residual import *
import shift_gate as recent
pool=Path('private/coverage/head')
H=128
def message(p,items):
    # Both message matrices were computed at the prediction date, independently of relevance.
    rows=np.repeat(np.arange(len(items)),items.shape[1])
    values=[]
    for w,c,prior in p.lifts[1:]:
        obs=np.asarray(w[rows,items.ravel()]).reshape(items.shape)
        expected=c.cpu().numpy()[:,None]*prior.cpu().numpy()[items]
        values.append(obs-np.log1p(expected/(.001+expected)))
    return np.stack(values,-1)
@torch.no_grad()
def extract(tag):
    t=time.time()
    for d in domains(tag):
        for j in [3,4,5]:
            folder=pool/tag/(d+str(j));folder.mkdir(exist_ok=True,parents=True)
            todo=[s for s in seeds if not (folder/f'{s}.npz').exists()]
            if not todo:continue
            states={}
            for name in ['real','swap']:
                p=recent.setup(tag,d,j,42,name=='swap')
                states[name]=p
                np.savez(folder/(name+'.npz'),quality=p.quality.cpu().numpy(),long=p.allpast.cpu().numpy(),
                    act=p.active.cpu().numpy(),ids=p.uid,gap=p.gap)
            p=states['real']
            for s in todo:
                scores=np.load(root/tag/str(s)/f'{d}{j}.npy',mmap_mode='r')
                slopes=model(p,'local',local_params(tag,s,d)['local'])[0]
                idx=[];vals=[];ref=[]
                for sl in batches(p.n):
                    y=gpu(np.array(scores[sl]))+slopes[sl]@p.item.T
                    z,col=y.topk(H)
                    vals.append(z.cpu().numpy());idx.append(col.cpu().numpy())
                    if j!=3:ref.append(ranks(y,p,sl).cpu().numpy())
                idx=np.vstack(idx);v=np.vstack(vals)
                inside=idx==p.y.cpu().numpy()[:,None]
                label=np.where(inside.any(1),inside.argmax(1),-1)
                rec=dict(logits=v,label=label,cols=idx.astype('i'))
                if j!=3:
                    ref=np.hstack(ref);rec['local']=ref
                    prev=np.load(root/tag/str(s)/f'{d}_residual.npz')[str(j)+'/local']
                    assert np.max(abs(ref-prev))<2 and not ((ref!=prev)&(prev<=10)).any()
                    assert np.array_equal(label>=0,ref[1]<=H)
                    # A reranked item can only change its sampled order against other items in this head.
                    c=p.c.cpu().numpy()
                    rec['sample_head']=np.stack([np.isin(a,b[1:]) for a,b in zip(idx,c)])
                for name,st in states.items():rec[name]=message(st,idx)
                np.savez(folder/f'{s}.npz',**rec)
            del p,states,st
            print(tag,d,j,int(time.time()-t),flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:extract(tag)
