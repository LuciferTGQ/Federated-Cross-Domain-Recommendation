"""No retraining. History shuffle and full training-catalog evaluation on frozen models."""
from hcdr_seq import *
import csv
@torch.no_grad()
def score(m,b):
    m.eval()
    x,y,c=b.s['test']
    last=(y>=0).sum(1)-1
    row=torch.arange(len(x),device=x.device)
    feat=m.encode(b.frames[-1])
    def predict(xx):
        z=m.predict(xx,b.indices['test'],feat)
        return m.logits(z,xx,row,last,3)
    def values(v):
        r=1+(v>v.gather(1,c[:,:1])).sum(1).cpu().numpy()
        return np.column_stack((1/r,r<=10,(r<=10)/np.log2(1+r))).mean(0)*100
    def panel(v):
        return stats(v.gather(1,c).cpu().numpy())
    v=predict(x)
    sample=panel(v)
    assert not (x==c[:,:1]).any()
    # Only mask the input tokens, not other items from the user's future.
    v=F.pad(v,(0,1))
    v.scatter_(1,x,-torch.inf)
    full=values(v[:,:-1])
    idx=torch.arange(x.size(1),device=x.device)[None,:]
    def shuffle(fix):
        vals=[]
        for seed in range(5):
            rng=torch.Generator(device=x.device).manual_seed(7300+seed)
            a=torch.rand(x.shape,generator=rng,device=x.device)
            key=torch.where(idx<=last[:,None]-fix,a,idx+2.)
            vals.append(panel(predict(x.gather(1,key.argsort(1)))))
        return np.mean(vals,0)
    return dict(sample=sample,full=full,shuffle=shuffle(0),keep_last=shuffle(1))

if __name__=='__main__':
    torch.manual_seed(17)
    uid,_=data_all()
    sets=[build(uid,d) for d in dom]
    name=out.name if amazon else 'shop' if shop else 'douban'
    target=Path('temporal_graph')/(name+'_order.csv')
    only=sys.argv[1:]
    rows=[]
    if only and target.exists():
        with target.open() as f:rows=[q for q in csv.DictReader(f) if q['model'] not in only]
    for p in sorted(out.glob('*/done.json')):
        r=json.loads(p.read_text())
        k=r.get('method')
        if only and k not in only:continue
        if k not in (*STREAM,'direct','mean','seqMix','localH'):continue
        vals=[]
        for sd,b in zip(torch.load(p.parent/'best.pt',map_location='cpu',weights_only=True),sets):
            m=SeqHCDR(b,k).cuda()
            # Older GRU and mean checkpoints predate the optional mixture scalar.
            if k in ('direct','mean','localH'):sd.setdefault('mix_logit',m.mix_logit.detach())
            m.load_state_dict(sd)
            vals.append(score(m,b))
        np.testing.assert_allclose([v['sample'] for v in vals],r['test'],atol=.002)
        for metric in vals[0]:
            a=np.stack([v[metric] for v in vals])
            for d,z in zip(dom+['macro'],[*a,a.mean(0)]):
                rows.append(dict(model=k,seed=r['seed'],condition=metric,domain=d,MRR=z[0],HR10=z[1],NDCG10=z[2]))
        print(p.parent.name,'sample/full/shuffle/last fixed',*[round(np.mean([z[t][0] for z in vals]),4) for t in vals[0]],flush=True)
    with target.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
