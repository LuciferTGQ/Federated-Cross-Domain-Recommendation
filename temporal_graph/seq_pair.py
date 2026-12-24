"""Within-branch scoring on the original chronological FedHCDR training loop."""
from hcdr_seq import *
from comm_train import sync
folder=out/'pairing';folder.mkdir(exist_ok=True)
class PairSeq(SeqHCDR):
    def __init__(self,b,head):
        super().__init__(b,'stream')
        self.head=head
        self.drop_pair=False
        self.intervention=None
    def predict(self,x,users,features):
        self.users=users
        return super().predict(x,users,features)
    def logits(self,z,x,row,pos,j):
        scores=super().logits(z,x,row,pos,j)
        if self.drop_pair or not j:return scores
        hi,lo=self.enc.hi_model,self.enc.lo_model
        mask=self.visible[self.users].float()[:,None]
        for branch,U,V,raw in [('hi',hi.U_e,hi.V_e,hi.item_emb_e.weight),
                               ('lo',lo.U_s,lo.V_s,lo.item_emb_s.weight)]:
            if self.intervention==branch:continue
            if self.head=='table':V=raw
            v=F.normalize(V,dim=1)
            u=F.normalize(U[self.users],dim=1)*mask
            if self.head=='user':
                q=u[row]
            else:
                # Normalized causal preference in each branch. Only positions <= pos are gathered.
                toks=F.embedding(x,F.pad(v,(0,0,0,1)))
                t=torch.arange(x.size(1),device=x.device,dtype=v.dtype)
                weight=torch.ones_like(t)
                if self.head in ('recent','table') and self.intervention!='even':
                    weight=torch.exp2(t*(-.5 if self.intervention=='backward' else .5))
                p=F.normalize((toks*weight[None,:,None]).cumsum(1)[row,pos],dim=-1)
                q=F.normalize(p+u[row],dim=-1)
            scores=scores+q@v.T
        return scores
    def encode(self,frame):
        if frame is not None:self.visible=frame[3]
        return super().encode(frame)
def setup():
    torch.manual_seed(17)
    uid,_=data_all()
    return [build(uid,d) for d in dom],len(uid)
def train_arm(sets,total,head,mode,seed):
    directory=folder/f'{head}_{mode}_{seed}'
    if (directory/'valid.json').exists():return
    directory.mkdir(exist_ok=True)
    torch.manual_seed(seed);torch.cuda.reset_peak_memory_stats()
    ms=[PairSeq(b,head).cuda() for b in sets]
    for m in ms[1:]:m.enc.lo_model.user_hyper_gcn_lo.load_state_dict(ms[0].enc.lo_model.user_hyper_gcn_lo.state_dict())
    opts=[torch.optim.Adam(m.parameters(),lr=.003) for m in ms]
    w=np.array([int((b.s['train'][1]>=0).sum()) for b in sets],float)
    best=-1;hist=[];teachers=[None]*len(ms)
    sys.path.insert(0,'.')
    import round_cooling
    start=time.time()
    for rnd in range(1,26):
        round_cooling.cool()
        for m,b,opt,teacher in zip(ms,sets,opts,teachers):
            m.train()
            x=b.s['train'][0];batches=[]
            for j,(ix,targets) in enumerate(b.groups):
                for u in ix[torch.randperm(len(ix),device='cuda')].split(896):batches.append((j,u))
            for index in torch.randperm(len(batches)).tolist():
                j,u=batches[index]
                y=b.groups[j][1][u];ok=y>=0
                opt.zero_grad(set_to_none=True)
                f=m.encode(b.frames[j]);z=m.predict(x[u],u,f)
                loss=F.cross_entropy(m.logits(z,x[u],*ok.nonzero(as_tuple=True),j),y[ok])
                if j>0:
                    msg=None if teacher is None else teacher[j]
                    dummy=msg is not None and msg[0] is None
                    loss=loss+m.aux(u,None if dummy else msg,b.frames[j],f)
                    if dummy:
                        count=int((b.frames[j][3][u]&msg[1][u]).sum())
                        if count:torch.randperm(count,device='cuda')
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),5)
                opt.step()
        teachers=aggregate(ms,sets,w/w.sum(),total,'stream') if mode=='fed' else sync(ms,sets,w/w.sum(),total,mode)
        vs=np.array([stats(q) for q in evaluate(ms,sets,'valid')])
        hist.append(vs.tolist());val=vs.mean(0)[0]
        print(head,mode,seed,rnd,round(val,4),round(time.time()-start,1),flush=True)
        if val>best:
            best=val;at=rnd
            torch.save([m.state_dict() for m in ms],directory/'best.pt')
        elif rnd-at>=4:break
    result=dict(head=head,mode=mode,seed=seed,best=at,score=best,history=hist,seconds=time.time()-start,peakMB=torch.cuda.max_memory_allocated()/1e6)
    (directory/'valid.json').write_text(json.dumps(result,indent=1))
if __name__=='__main__':
    datasets,nusers=setup()
    for seed in map(int,sys.argv[1].split(',')):
        for arm in sys.argv[2:]:
            head,mode=arm.split('_')
            train_arm(datasets,nusers,head,mode,seed)
