"""Learn source-conditioned relative similarities without comparing domain coordinates."""
from relation_model import *
class Relational:
    def __init__(self,mode):
        self.mode=mode
        self.messages={};self.maps={};self.stats=[];self.trace=[]
    @torch.no_grad()
    def refresh(self,ms,sets,rnd):
        # Full completed snapshot only. Teacher is detached, frozen for the following round.
        banks={}
        for b,m in zip(sets,ms):
            m.eval()
            for j in (1,2):
                a,v,r,_,_=b.frames[j]
                banks[j,b.domain]=m.enc.graph_convolution_lo(a,v,r).detach()
        self.messages={};users=0
        for b in sets:
            for j in (1,2):
                peers=[]
                for (t,s),(ix,_) in b.evidence.items():
                    if j!=t:continue
                    key=(j,b.domain,s)
                    if key not in self.maps:
                        edges=np.load(out/b.tag/(b.domain+str(j))/(s+'ids.npz'))
                        to=edges['b']
                        if self.mode=='scramble':to=to[edges['p']]
                        inv=np.full(len(b.gids),-1,'i');inv[ix]=np.arange(len(ix))
                        self.maps[key]=gpu(ix),gpu(to),gpu(inv)
                    a,u,inv=self.maps[key]
                    v=banks[j,s][u]
                    v=F.normalize(v-v.mean(0),dim=1,eps=1e-5)
                    peers.append((a,inv,v))
                    users+=len(u)
                self.messages[j,b.domain]=peers
        stat=dict(round=rnd,profiles=users,groups=len(self.trace))
        if self.trace:
            t=torch.stack(self.trace)
            stat.update(pairs=int(t[:,0].sum()),meanKL=float(t[:,1].mean()))
        self.stats.append(stat);self.trace=[]
    def __call__(self,m,b,us,j):
        if not self.messages:return 0.
        loss=[]
        for a,inv,v in self.messages[j,b.domain]:
            pos=inv[us];pos=pos[pos>=0].long()
            n=len(pos)
            if n<8:continue
            z=m.enc.lo_model.U_s
            student=F.normalize(z[a[pos]]-z[a].mean(0),dim=1,eps=1e-5)
            teacher=v[pos]
            def sim(x):
                # Same diagonal mask on both sides; no self-matches.
                score=(x@x.T)*8
                score.fill_diagonal_(-1e4)
                return score
            t=sim(teacher)
            if self.mode=='uniform':t=torch.zeros_like(t).fill_diagonal_(-1e4)
            p=t.softmax(1)
            k=F.kl_div(sim(student).log_softmax(1),p,reduction='batchmean')
            loss.append(k)
            self.trace.append(torch.stack([k.new_tensor(n*(n-1)),k.detach()]))
        return .1*torch.stack(loss).mean() if loss else 0.
if __name__=='__main__':
    big=sys.argv[1]=='expanded'
    bs,total=ready(big)
    for seed in map(int,sys.argv[2].split(',')):
        for mode in sys.argv[3:]:
            train(bs,total,mode,seed,big,create,Relational(mode))
            gc.collect()
