"""One validation rule per model, frozen once for both test protocols. Daily Douban only."""
from seq_pair import *
from sparse_summary import seeds,metrics
import gc
dest=Path('temporal_graph/pairing');dest.mkdir(exist_ok=True)
grid=[0.,.125,.25,.5,1.]
def tensor(a):return torch.as_tensor(a,device='cuda')
def priors(d,part):
    panel=out/'flow'/(d+('3' if part=='valid' else '4'))
    c=np.load(panel/'panel.npz')['c']
    w=json.loads(Path('temporal_graph/flow/rhythm.json').read_text())[d]['forward']
    score=0
    for f,ws in [('readout',w[:5]),('time',w[5:])]:
        x=np.load(panel/(f+'.npy'),mmap_mode='r')
        score=score+torch.einsum('ijk,k->ij',tensor(np.array(x)).float(),tensor(ws))
    return score,c
def lookup(mode,seed):
    if mode in ('stream','bagStream'):return out/f'{mode}{seed}'
    if mode=='noComm':return out/'transfer'/f'silent{seed}'
    return folder/f'{mode}_{seed}'
def ranks(logits,x,c):
    ii,jj=torch.where(x<logits.shape[1])
    z=logits.clone()
    z[ii,x[ii,jj]]=-torch.inf
    s=z.gather(1,c);ref=s[:,:1]
    items=torch.arange(z.size(1),device=x.device)
    return torch.stack([1+((s>ref)|((s==ref)&(c<c[:,:1]))).sum(1),
                        1+((z>ref)|((z==ref)&(items< c[:,:1]))).sum(1)]).cpu().numpy()
@torch.no_grad()
def score(m,b,d,part):
    f=m.encode(b.frames[3])
    if part=='train':
        xs=[a[1:] for a in records(d,'train')]
        x=pad_sequence([torch.tensor(v,dtype=torch.long) for v in xs],batch_first=True,padding_value=b.n).cuda()
        uid=torch.arange(len(x),device=x.device)
    else:
        x=b.s[part][0];uid=b.indices[part]
    def predict(y,users):
        z=m.predict(y,users,f)
        return m.logits(z,y,torch.arange(len(y),device=x.device),(y<b.n).sum(1)-1,3)
    if part=='train':
        # Mean logits over all training histories. No test-cohort normalization.
        return sum(predict(y,u).sum(0) for y,u in zip(x.split(512),uid.split(512)))/len(x)
    return predict(x,uid)
def run(modes):
    assert not amazon and not shop
    sets,_=setup()
    prior={(d,part):priors(d,part) for d in dom for part in ['valid','test']}
    for d,b in zip(dom,sets):
        for part in ['valid','test']:
            assert np.array_equal(b.s[part][2].cpu().numpy(),prior[d,part][1])
    for seed in seeds:
        for mode in modes:
            src=lookup(mode,seed)
            destdir=folder/f'eval_{mode}_{seed}'
            if (destdir/'metrics.json').exists():continue
            destdir.mkdir(exist_ok=True)
            info=json.loads((src/('valid.json' if (src/'valid.json').exists() else 'done.json')).read_text())
            record={k:info[k] for k in ['best','seconds','peakMB','history']}
            states=torch.load(src/'best.pt',map_location='cpu',weights_only=True)
            ms=[]
            for b,state in zip(sets,states):
                head=mode.split('_')[0]
                m=PairSeq(b,head).cuda().eval()
                m.load_state_dict(state)
                m.drop_pair=mode in ['stream','noComm']
                ms.append(m)
            centers=[score(m,b,d,'train') for d,m,b in zip(dom,ms,sets)]
            for part in ['valid','test']:
                curves=[];rows={}
                for d,b,m,center in zip(dom,sets,ms,centers):
                    x,_,c=b.s[part];pr=prior[d,part][0]
                    z=score(m,b,d,part)
                    rows[d+'_raw']=ranks(z,x,c)
                    rows[d+'_prior']=ranks(pr,x,c)
                    if not m.drop_pair:
                        m.drop_pair=True
                        rows[d+'_cut']=ranks(score(m,b,d,part),x,c)
                        m.drop_pair=False
                    if mode=='recent_fed' and part=='test':
                        # Change one ingredient of the added score at a time, without touching the main GRU or graph path.
                        for iv in ('hi','lo','even','backward'):
                            m.intervention=iv
                            rows[d+'_drop_'+iv]=ranks(score(m,b,d,part),x,c)
                        m.intervention=None
                    if part=='valid':
                        curves.append([metrics(ranks(pr+a*(z-center),x,c)).mean(1) for a in grid])
                    else:
                        rows[d+'_mixed']=ranks(pr+alpha*(z-center),x,c)
                if part=='valid':
                    curve=np.mean(curves,0)
                    alpha=grid[curve[:,1,0].argmax()]
                    record.update(grid=grid,curve=curve.tolist(),alpha=alpha)
                record[part]={k:metrics(v).mean(1).tolist() for k,v in rows.items()}
                np.savez(destdir/(part+'.npz'),**rows)
            (destdir/'metrics.json').write_text(json.dumps(record))
            print(mode,seed,info['best'],alpha,[np.round(np.mean([record['test'][d+'_'+k] for d in dom],0)[:,0],4).tolist() for k in ['raw','mixed']],flush=True)
            del ms,states;gc.collect()
if __name__=='__main__':run(sys.argv[1:])
