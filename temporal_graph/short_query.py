"""Diagnostic: restrict visible input tokens only. This is NOT user cold start."""
from joint import *
import csv
torch.manual_seed(17)
uid,_=data_all()
sets=[dataset(uid,d) for d in dom]
rows=[]
@torch.no_grad()
def run(seed):
    ms=[]
    for b,state in zip(sets,torch.load(folder/f'bridge{seed}/best.pt',weights_only=True,map_location='cpu')):
        m=Joint(b,'bridge').cuda().eval()
        m.load_state_dict(state);ms.append(m)
    msg=messages(ms,3,len(uid))
    for i,(b,m,d) in enumerate(zip(sets,ms,dom)):
        f=m.encode(b.frames[3])
        for part in ['valid','test']:
            x,y,c=b.s[part]
            u=b.indices[part]
            sel=torch.from_numpy(np.load(out/(d+part+'.npz'))['overlap']).cuda()
            lengths=(y>=0).sum(1)
            for k in [2,4,8,16]:
                start=(lengths-k).clamp_min(0)
                index=start[:,None]+torch.arange(min(k,x.size(1)),device=x.device)
                xx=x.gather(1,index.clamp_max(x.size(1)-1)).masked_fill(index>=lengths[:,None],b.n)
                z=m.predict(xx,u,f)
                pos=lengths.clamp_max(k)-1
                for test in ['real','cut','wrong']:
                    scores=m.score(z,xx,u,torch.arange(len(x),device='cuda'),pos,3,msg[i],intervene=test)[0]
                    v=scores.gather(1,c)[sel]
                    r=1+(v[:,1:]>v[:,:1]).sum(1).cpu().numpy()
                    rows.append([seed,part,k,d,test,len(r),100*np.mean(1/r),100*np.mean(r<=10),100*np.mean((r<=10)/np.log2(r+1))])
    print('finished',seed,flush=True)
for seed in (42,2026,2027):run(seed)
with open('temporal_graph/joint_results/short_query.csv','w',newline='') as f:
    csv.writer(f).writerows([['seed','part','last_k','domain','condition','n','MRR','HR10','NDCG10']]+rows)
for part in ['valid','test']:
    for k in [2,4,8,16]:
        print(part,k,*[round(np.mean([r[6] for r in rows if r[1]==part and r[2]==k and r[4]==t]),5) for t in ['real','cut','wrong']])
