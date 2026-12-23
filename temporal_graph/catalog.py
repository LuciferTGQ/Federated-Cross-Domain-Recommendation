"""Apply unchanged learned coefficients and checkpoints over the training catalog."""
from hcdr_seq import *
import prefix_panel as pp
import scipy.sparse as sp
import csv
torch.manual_seed(17)
uid,_=data_all()
coef=json.loads((pp.out/'order_weights.json').read_text())['rules']
ab=json.loads((pp.out/'ablation.json').read_text())
rows=[]
seeds=[42] if shop or amazon else [42,2026,2027]
keys=['unordered','direction','clock','avg','benefit']
@torch.no_grad()
def evaluate_one(d,i):
    b=build(uid,d)
    x,y,c=b.s['test']
    hist=[r[1:-1] for r in records(d,'test')]
    pos=(y>=0).sum(1)-1
    h,recent=pp.matrix(d,END)
    g,fwd=pp.operators(d,h,END)
    n=h.shape[1]
    freq=h.sum(0).A1
    rb=np.log((recent.sum(0).A1+1)/(freq+2))
    for seed in seeds:
        m=SeqHCDR(b,'stream').cuda().eval()
        m.load_state_dict(torch.load(out/('stream'+str(seed))/'best.pt',map_location='cpu',weights_only=True)[i])
        z=m.predict(x,b.indices['test'],m.encode(b.frames[3]))
        logits=m.logits(z,x,torch.arange(len(x),device=x.device),pos,3).cpu().numpy()
        goal=c[:,0].cpu().numpy()
        results={k:[] for k in ['native']+keys}
        for start in range(0,len(hist),256):
            ix=slice(start,start+256)
            hh=hist[ix]
            mat=sp.csr_matrix((np.ones(sum(map(len,hh)),'f'),np.concatenate(hh),np.cumsum([0]+list(map(len,hh)))),shape=(len(hh),n))
            last=[a[-1] for a in hh]
            def log(q):return np.log1p(q.toarray()*100)
            sig=[np.log1p(freq)[None,:],rb[None,:],log(mat@g),log(mat@fwd),log(g[last]),log(fwd[last])]
            sig=[v.astype('f2').astype('f') for v in sig]
            for k in results:
                score=logits[ix].copy()
                if k!='native':
                    a=ab[k][str(seed)]['a']
                    bias=np.zeros_like(score)
                    for w,q in zip(coef[d][k],sig):
                        if w:bias+=w*q
                    score+=a*bias
                score[mat.nonzero()]=-np.inf
                r=1+(score>score[np.arange(len(hh)),goal[ix],None]).sum(1)
                results[k].extend(r.tolist())
        for k,rr in results.items():
            rr=np.array(rr)
            np.save(pp.out/f'catalog_{d}_{k}_{seed}.npy',rr)
            rows.append([d,seed,k,*list(100*np.array([np.mean(1/rr),np.mean(rr<=10),np.mean((rr<=10)/np.log2(rr+1))]))])
        print(d,seed,[round(r[3],4) for r in rows[-len(results):]],flush=True)
for i,d in enumerate(dom):evaluate_one(d,i)
with (pp.out/'catalog.csv').open('w',newline='') as f:
    csv.writer(f).writerows([['domain','seed','kind','MRR','HR10','NDCG10']]+rows)
