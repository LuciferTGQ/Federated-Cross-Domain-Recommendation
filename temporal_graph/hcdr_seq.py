"""Sequence training over the repository's actual HL_HF, no posthoc score required."""
from sequence import *
from graph import data_all, END, dayfile
from snapshots import cuts,steps
from types import SimpleNamespace,MethodType
from models.hl_filter.hl_hf_model import HL_HF
from models.hl_filter.gcn import GraphConvolution
from losses import Discriminator,HingeLoss
args=SimpleNamespace(gpu=0,cuda=True,n_rw=steps)
# Reuse a precomputed transpose for the directed perturbation. Unperturbed
# A is symmetric for both sides of a binary incidence matrix.
class Propagate(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,edge):
        ctx.back=edge[1]
        return torch.sparse.mm(edge[0],x)
    @staticmethod
    def backward(ctx,g):
        return torch.sparse.mm(ctx.back,g.contiguous()),None
def sparse_forward(self,x,edge):
    z=x@self.weight
    sign=1 if self.mode=='low' else -1
    return sign*Propagate.apply(z,edge)+(1+sign*self.beta)*z+self.bias
def snapshots(d):
    frames=[None]
    for j in (1,2,3):
        a,v,r,mask=torch.load(out/'sorted_graph'/f'{d}{j}.pt',map_location='cpu',weights_only=True)
        a,v,r,mask=[t.cuda() for t in (a,v,r,mask)]
        aug=None
        if j<3:
            vals=a.values()*(torch.rand_like(a.values())>=.05)
            z=torch.sparse_csr_tensor(a.crow_indices(),a.col_indices(),vals,size=a.shape,device='cuda')
            aug=(z,z.transpose(0,1).to_sparse_csr())
        frames.append(((a,a),(v,v),r,mask,aug))
    return frames
def build(uid,d):
    n,s=data(d)
    train=records(d,'train')
    times=json.loads((root/d/dayfile).read_bytes())
    t=pad_sequence([torch.tensor([v for v in row[1:] if v<END],dtype=torch.long) for row in times],batch_first=True,padding_value=-1).cuda()
    x,y,_=s['train']
    assert torch.equal(t.ge(0),y.ge(0))
    groups=[]
    for left,right in zip(cuts,cuts[1:]):
        targets=y.masked_fill((t<left)|(t>=right),-1)
        ix=torch.where(targets.ge(0).any(1))[0]
        groups.append((ix,targets))
    users={r[0]:j for j,r in enumerate(train)}
    gids=torch.tensor([uid[k] for k in users],device='cuda')
    indices={k:torch.tensor([users[r[0]] for r in records(d,k)],device='cuda') for k in ['valid','test']}
    return SimpleNamespace(n=n,s=s,gids=gids,groups=groups,indices=indices,frames=snapshots(d))
STREAM=('lastH','stream','localStream','bagStream','plainStream','flatStream')
def neighbors(frame):
    # Only item edges computed from a completed earlier interval.
    if frame is None:return None
    a=frame[1][0].cpu()
    ptr,ind,val=[t.numpy() for t in (a.crow_indices(),a.col_indices(),a.values())]
    width=128
    ids=np.zeros((a.size(0)+1,width),np.int32)
    weight=np.zeros_like(ids,dtype='f')
    for k,(i,j) in enumerate(zip(ptr,ptr[1:])):
        pos=np.flatnonzero((ind[i:j]!=k)&(val[i:j]>0))+i
        if len(pos)>width:pos=pos[np.argsort(-val[pos],kind='stable')[:width]]
        ids[k,:len(pos)]=ind[pos]
        weight[k,:len(pos)]=val[pos]
    return torch.as_tensor(ids,device='cuda'),torch.as_tensor(weight,device='cuda')

class SeqHCDR(nn.Module):
    def __init__(self,b,kind):
        super().__init__()
        self.kind=kind
        self.stream=kind in STREAM
        if self.stream:
            if not hasattr(b,'lookup'):b.lookup=[neighbors(f) for f in b.frames]
            self.lookup=b.lookup
        self.enc=HL_HF(len(b.gids),b.n,args)
        for m in self.enc.modules():
            if isinstance(m,GraphConvolution):m.forward=MethodType(sparse_forward,m)
        self.disc=Discriminator(128)
        self.hinge=HingeLoss(.3)
        self.project=nn.Linear(256,64)
        self.seq=nn.GRU(64,64,batch_first=True)
        self.user=nn.Linear(256,64,bias=False)
        self.out=nn.Linear(64,b.n)
        self.mix_logit=nn.Parameter(torch.tensor(-1.0))
        if kind=='lastH':
            self.last_gate=nn.Parameter(torch.tensor([-2.,0.]))
        if self.stream:
            with torch.random.fork_rng(devices=[]):self.strength=nn.Linear(64,1)
            nn.init.zeros_(self.strength.weight)
            nn.init.zeros_(self.strength.bias)
    def logits(self,z,x,row,pos,j):
        h=z[row,pos]
        base=self.out(h)
        if not self.stream or not j:return base
        # Read an ordered prefix of item-hypergraph rows, never the next token.
        # Identical computation in training and evaluation; independent of candidates.
        idx,w=self.lookup[j]
        step=torch.arange(x.shape[1],device=x.device)
        dist=pos[:,None]-step[None,:]
        a=(dist>=0).float()
        if self.kind not in ('bagStream','flatStream','lastH'):
            a=a*torch.exp2(-dist.clamp_min(0)*.5)
            a=a*(pos[:,None]+1)/a.sum(1,keepdim=True)
        items=x[row]
        bias=torch.zeros_like(base)
        bias.scatter_add_(1,idx[items].flatten(1).long(),(a[:,:,None]*w[items]).flatten(1))
        return base+F.softplus(self.strength(h))*torch.log1p(100*bias)
    def encode(self,frame):
        hi,lo=self.enc.hi_model,self.enc.lo_model
        if frame is None or self.kind in ('id','idMix','plainStream'):
            return None,self.project(torch.cat([hi.item_emb_e.weight,lo.item_emb_s.weight],1)),None
        a,v,r,mask,z=frame
        self.enc.graph_convolution_hi(a,v)
        result=self.enc.graph_convolution_lo(a,v,r,z if self.training else None)
        items=self.project(torch.cat([hi.V_e,lo.V_s],1))
        long=self.user(torch.cat([hi.U_e,lo.U_s],1))*mask[:,None]
        return long,items,result
    def predict(self,x,users,features):
        long,items,_=features
        seq=F.dropout(F.embedding(x,F.pad(items,(0,0,0,1))),.2,self.training)
        if self.kind=='mean' or self.kind.endswith('Mix') or self.stream:
            h=seq.cumsum(1)/torch.arange(1,x.size(1)+1,device=x.device)[None,:,None]
            if self.kind=='lastH':
                # Does the final item suffice? Keep graph votes uniform and
                # interpolate the last embedding with the running mean.
                agreement=F.cosine_similarity(seq,h,dim=-1).unsqueeze(-1)
                strength=torch.sigmoid(self.last_gate[0]+self.last_gate[1]*agreement)
                h=h+strength*(seq-h)
            elif self.kind not in ('mean','bagStream'):
                h=h+torch.sigmoid(self.mix_logit)*self.seq(seq)[0]
        else:h=self.seq(seq)[0]
        return h if long is None else h+.25*long[users,None,:]
    def aux(self,us,teacher,frame,features):
        if features[0] is None:return 0.
        hi,lo=self.enc.hi_model,self.enc.lo_model
        mask=frame[3]
        us=us[mask[us]]
        if not len(us):return 0.
        ue=hi.U_e[us];s=lo.U_s[us];aug=lo.aug_U_s[us]
        zg,za=features[2][1:]
        def kt(x,y):
            perm=torch.randperm(len(x),device=x.device)
            return self.hinge(self.disc(x,y.detach()),self.disc(x[perm],y.detach())).mean()
        def contrast(pos,neg):return F.softplus(-pos).mean()+F.softplus(neg).mean()
        pos=self.disc(zg,s)
        cl=contrast(pos,self.disc(zg,aug))+contrast(pos,self.disc(za,s))
        loss=2*cl+2*kt(s,ue)
        if teacher is not None:
            keep=teacher[1][us]
            if keep.any():loss=loss+2*kt(ue[keep],teacher[0][us][keep])
        return loss
@torch.no_grad()
def aggregate(ms,sets,ww,total,kind):
    if kind in ('localH','id','localMix','idMix','localStream','plainStream'):return [None]*len(ms)
    exchange(ms,ww,('enc.lo_model.user_hyper_gcn_lo.',))
    if kind in ('params','paramMix'):return [None]*len(ms)
    result=[[None,None,None] for _ in ms]
    for j in (1,2):
        glob=torch.zeros(total,128,device='cuda')
        wt=torch.zeros(total,1,device='cuda')
        count=torch.zeros(total,device='cuda')
        for m,b,w in zip(ms,sets,ww):
            m.eval()
            a,v,r,mask,_=b.frames[j]
            u=m.enc.graph_convolution_lo(a,v,r)
            ids=b.gids[mask]
            glob[ids]+=float(w)*u[mask]
            wt[ids]+=float(w);count[ids]+=1
        glob/=wt.clamp(min=1e-8)
        for q,b in zip(result,sets):
            q[j]=(glob[b.gids],count[b.gids]>1)
    return result
@torch.no_grad()
def evaluate(ms,sets,part,reverse=False):
    arrays=[]
    for m,b in zip(ms,sets):
        m.eval()
        x,y,c=b.s[part];lens=(y>=0).sum(1)
        if reverse:
            j=torch.arange(x.shape[1],device='cuda')[None,:]
            x=x.gather(1,torch.where(j<lens[:,None],lens[:,None]-1-j,j))
        z=m.predict(x,b.indices[part],m.encode(b.frames[-1]))
        logits=m.logits(z,x,torch.arange(len(z),device=x.device),lens-1,3)
        arrays.append(logits.gather(1,c).cpu().numpy())
    return arrays
def train(kind,seed,sets,total):
    path=out/(kind+str(seed))
    if (path/'done.json').exists():return
    path.mkdir(exist_ok=True)
    start=time.time()
    torch.manual_seed(seed)
    ms=[SeqHCDR(b,kind).cuda() for b in sets]
    for m in ms[1:]:m.enc.lo_model.user_hyper_gcn_lo.load_state_dict(ms[0].enc.lo_model.user_hyper_gcn_lo.state_dict())
    opts=[torch.optim.Adam(m.parameters(),lr=.003) for m in ms]
    w=np.array([int((b.s['train'][1]>=0).sum()) for b in sets],float)
    best=-1;hist=[];teachers=[None]*len(ms)
    sys.path.insert(0,'.')
    import round_cooling
    for rnd in range(1,26):
        round_cooling.cool()
        for m,b,opt,teacher in zip(ms,sets,opts,teachers):
            m.train()
            x=b.s['train'][0]
            batches=[]
            for j,(ix,targets) in enumerate(b.groups):
                for u in ix[torch.randperm(len(ix),device='cuda')].split(896):
                    batches.append((j,u))
            for index in torch.randperm(len(batches)).tolist():
                j,u=batches[index]
                y=b.groups[j][1][u]
                opt.zero_grad(set_to_none=True)
                f=m.encode(b.frames[j])
                z=m.predict(x[u],u,f)
                ok=y>=0
                loss=F.cross_entropy(m.logits(z,x[u],*ok.nonzero(as_tuple=True),j),y[ok])
                if j>0:loss=loss+m.aux(u,None if teacher is None else teacher[j],b.frames[j],f)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),5)
                opt.step()
        teachers=aggregate(ms,sets,w/w.sum(),total,kind)
        vs=np.array([stats(q) for q in evaluate(ms,sets,'valid')])
        hist.append(vs.tolist());val=vs.mean(0)[0]
        print(kind,seed,rnd,round(val,4),round(time.time()-start,1),round(torch.cuda.max_memory_allocated()/1e6),flush=True)
        if val>best:
            best=val;at=rnd
            torch.save([m.state_dict() for m in ms],path/'best.pt')
        elif rnd-at>=4:break
    for m,sd in zip(ms,torch.load(path/'best.pt',weights_only=True)):m.load_state_dict(sd)
    res=dict(method=kind,seed=seed,best=at,history=hist)
    for label in ('valid','test','reverse'):
        a=evaluate(ms,sets,('test' if label=='reverse' else label),label=='reverse')
        np.savez(path/(label+'.npz'),**dict(zip(dom,a)))
        vals=np.array([stats(t) for t in a]);res[label]=vals.tolist()
        print(kind,seed,label,vals.mean(0),flush=True)
    res.update(seconds=time.time()-start,peakMB=torch.cuda.max_memory_allocated()/1e6)
    (path/'done.json').write_text(json.dumps(res,indent=1))
if __name__=='__main__':
    torch.manual_seed(17)
    uid,_=data_all()
    sets=[build(uid,d) for d in dom]
    for key in sys.argv[1:]:
        name,seed=key.split(':')
        train(name,int(seed),sets,len(uid))
