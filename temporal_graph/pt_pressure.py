"""Source signal against strong competitors rather than only random negatives."""
from relation_top import full_prior
from relation_rolling import *
from relation_forward import profiles
import csv
dst=Path('temporal_graph/personal');dst.mkdir(exist_ok=True)
store=Path('private/personal');store.mkdir(exist_ok=True)

@torch.no_grad()
def examine(tag,seed):
    big=tag=='expanded'
    bs,_=ready(big)
    _,ms,_=load(bs,big,'recent_silent',seed)
    coeff=json.loads((pub/f'{tag}_recent_silent_{seed}_joint.json').read_text())['coeff']
    result=[]
    for b,m in zip(bs,ms):
        d=b.domain
        b.h.append(rolling_history(d,b.gids.cpu().numpy(),big))
        c0=train_center(m,b)
        for j,part in [(3,'valid'),(4,'test')]:
            x,_,c=b.s[part];ids=b.indices[part].cpu().numpy()
            ops=source_ops(b,j,forward=True)
            w=coeff[d]['weights']
            stat=defaultdict(list)
            for sl,z in predict_batches(m,b,part):
                rows=torch.arange(len(z),device='cuda')
                t=full_prior(b,part,sl);s=t+coeff[d]['local']*(z-c0)
                a,r=torch.where(x[sl]<b.n);s[a,x[sl][a,r]]=-torch.inf
                y=c[sl,0]
                old=ranks(s,x[sl],c[sl])
                p=s.softmax(1);top=s.topk(10).indices
                joint=t+coeff[d]['neural']*(z-c0)
                for src,op in ops.items():
                    u=ids[sl];f=signal(op,u)
                    joint.add_(f,alpha=w[src])
                    ok=gpu(op[0][u]>=0)
                    true=f[rows,y]
                    support=f>0
                    a=support.gather(1,top).float().mean(1)
                    bgt=(p*support).sum(1)
                    g=(p*f).sum(1)
                    sg=(s.gather(1,c[sl]).softmax(1)*f.gather(1,c[sl])).sum(1)
                    v=torch.stack([true.gt(0).float(),a,bgt,true-sg,true-g,true-f.gather(1,top).mean(1)],1)
                    stat[src].append(v[ok].cpu().numpy())
                new=ranks(joint,x[sl],c[sl])
                stat['ALL'].append(np.stack([100/old[1],100/new[1],old[1],new[1]],1))
            for key,v in stat.items():
                a=np.concatenate(v)
                row=dict(domain=d,phase=part,source=key,n=len(a))
                if key=='ALL':
                    a0,a1,r0,r1=a.T
                    row.update(local=a0.mean(),real=a1.mean(),gain=np.maximum(a1-a0,0).mean(),loss=np.minimum(a1-a0,0).mean(),
                        top1_in=int(((r1==1)&(r0>1)).sum()),top1_out=int(((r1>1)&(r0==1)).sum()),
                        top10_in=int(((r1<=10)&(r0>10)).sum()),top10_out=int(((r1>10)&(r0<=10)).sum()))
                else:
                    row.update(weight=w[key],**dict(zip(['positive_lift','top10_lift','expected_lift','sample_gradient','catalog_gradient','top10_margin'],a.mean(0).tolist())))
                result.append(row)
            print(tag,d,part,len(a),round(a0.mean(),4),round(a1.mean(),4),flush=True)
    with (dst/(tag+'_pressure_'+str(seed)+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in result for k in r)))
        writer.writeheader();writer.writerows(result)
if __name__=='__main__':
    for tag in sys.argv[1:]:examine(tag,42)
