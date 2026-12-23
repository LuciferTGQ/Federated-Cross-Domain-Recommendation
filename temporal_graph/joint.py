"""Joint chronological FedHCDR readout and explicit source-prefix transfer."""
from hcdr_seq import *
sys.path.insert(0,'.')
import round_cooling as cooling
folder=out/'joint'
def dataset(uid,d):
    b=build(uid,d)
    b.name=d
    b.tables=[None]
    for j in range(1,4):
        with np.load(folder/f'{d}_{j}.npz') as f:
            assert f['cut']==cuts[j] and np.array_equal(b.gids.cpu().numpy(),f['global_id'])
            def to(k):return torch.as_tensor(f[k],device='cuda')
            a=torch.zeros((b.n,b.n),dtype=torch.float16,device='cuda')
            a[to('src').long(),to('dst').long()]=to('v').half()
            x=to('x').long()
            deg=to('degree')
            b.tables.append(SimpleNamespace(a=a,x=x,lens=(x<b.n).sum(1),warm=deg>0,
                                           freq=deg.log1p(),age=to('age')))
    return b

class Joint(SeqHCDR):
    def __init__(self,b,mode):
        self.fine=mode.startswith('fine')
        super().__init__(b,'stream' if self.fine else 'seqMix')
        self.mode=mode
        self.anchored=mode.startswith(('anchor','bridge','time','map','trust','steady','fine'))
        self.kernel=mode.startswith(('bridge','timeBridge','trust','steadyBridge','fineBridge'))
        if self.anchored:
            init='clock' if mode.startswith('time') else 'unordered' if mode=='anchorBag' else 'direction'
            w=json.loads((out/'transfer'/'weights.json').read_text())[b.name][init]
            self.prior=nn.Parameter(torch.tensor([w[2],w[3],w[4],w[5],w[0],w[1]]))
            if mode.endswith('Zero'):self.prior.data.copy_(torch.tensor([.5,.5,.25,.25,.25,0.]))
            self.temp=nn.Parameter(torch.tensor(0.))
        self.b=b
        with torch.random.fork_rng(devices=[]):
            self.graph_head=nn.Linear(64,6)
            nn.init.zeros_(self.graph_head.weight)
            self.graph_head.bias.data.copy_(torch.tensor([0.,0.,-1.,-1.,-1.,-2.]))
            if self.anchored:nn.init.zeros_(self.graph_head.bias)
            self.maps=nn.ModuleList([nn.Linear(64,64,bias=False) for _ in dom[:-1]])
            self.access=nn.Linear(64,len(dom)-1)
            nn.init.zeros_(self.access.weight)
            nn.init.constant_(self.access.bias,-2.)
    def score(self,z,x,u,row,pos,j,msg,truth=None,intervene='real'):
        h=z[row,pos]
        base=self.logits(z,x,row,pos,j) if self.fine else self.out(h)
        if j==0:return base,None
        tab=self.b.tables[j]
        recent=x[row,pos]
        # Aggregate the exact directed matrix over the prefix, with no label access.
        history=torch.zeros((len(row),self.b.n+1),dtype=torch.half,device=x.device)
        valid=torch.arange(x.shape[1],device=x.device)[None,:]<=pos[:,None]
        history.scatter_add_(1,x[row],valid.half())
        f=history[:,:-1]@tab.a
        r=history[:,:-1]@tab.a.T
        last=tab.a[recent]
        prior=tab.a.T[recent]
        if intervene=='flip':f,r,last,prior=r,f,prior,last
        if self.mode=='symmetric' or intervene=='sym':
            f=(f+r)*.5
            last=(last+prior)*.5
            r=f;prior=last
        if self.anchored:
            gate=self.prior*(1+.5*torch.tanh(self.graph_head(F.layer_norm(h,(64,)))))
            base=base*self.temp.sigmoid()
        else:gate=F.softplus(self.graph_head(h))
        def loggraph(a):return torch.log1p(a.float()*100)
        boost=gate[:,0:1]*loggraph(f+r)+gate[:,4:5]*tab.freq
        if self.mode not in ('unordered','anchorBag'):
            boost=boost+gate[:,2:3]*loggraph(last+prior)
        if self.mode not in ('unordered','last','anchorBag'):
            boost=boost+gate[:,1:2]*loggraph(f)+gate[:,3:4]*loggraph(last)
        if self.mode.startswith(('time','trend')):boost=boost+gate[:,5:6]*tab.age
        add=0.
        if msg is not None and intervene!='cut':
            access=self.access(h).sigmoid()
            for k,vec in enumerate(msg):
                value=vec[int(intervene=='wrong')][u][row]
                if self.kernel:
                    # A source user state matched against local item prototypes.
                    ext=(value@vec[2].T)*.125
                else:ext=self.maps[k](value)
                coef=access[:,k:k+1]
                if self.mode.startswith('trust'):
                    # Trust the source only when it retrieves earlier target events.
                    # Remove this user's own prototype contribution for every history item.
                    rel=vec[3][int(intervene=='wrong')][u][row,None]
                    coef=coef*rel
                add=add+coef*ext
            base=base+(add if self.kernel else F.linear(add,self.out.weight))
        if truth is not None:
            # Only train the structural ranking channel on queries with catalog support.
            # Cold targets use the full neural softmax; no label branch at inference.
            active=tab.warm[truth,None]
            boost=torch.where(active,boost,0.)
            base=base.masked_fill(active&(~tab.warm)[None,:],-1e6)
        combined=base+boost
        if self.anchored:combined=combined.masked_fill(history[:,:-1]>0,-1e6)
        return combined,gate

def uses_source(mode):return mode in ('cross','wrong','trendCross','trendWrong','bridge','bridgeWrong','map','mapWrong','timeBridge','timeBridgeWrong','timeMap','timeMapWrong','trust','trustWrong','steadyBridge','steadyBridgeWrong','fineBridge','fineBridgeWrong')
def wrong_source(mode):return mode=='wrong' or mode.endswith('Wrong')
@torch.no_grad()
def messages(ms,j,total):
    profiles=[]
    for i,m in enumerate(ms):
        b=m.b;tab=b.tables[j];m.eval()
        feat=m.encode(b.frames[j])
        ix=torch.where(tab.lens>0)[0]
        z=m.predict(tab.x[ix],ix,feat)[torch.arange(len(ix)),tab.lens[ix]-1]
        z=F.normalize(z-z.mean(0),dim=1)*8
        profile=torch.zeros(total,64,device='cuda');profile[b.gids[ix]]=z
        lengths=torch.zeros(total,dtype=torch.long,device='cuda')
        lengths[b.gids[ix]]=tab.lens[ix]
        profiles.append((profile,lengths))
    result=[]
    for i,m in enumerate(ms):
        ids=m.b.gids
        tmp=[]
        for k,(profile,lengths) in enumerate(profiles):
            if i==k:continue
            true=profile[ids];wrong=true.clone()
            for size in range(1,17):
                ix=torch.where(lengths[ids]==size)[0]
                if len(ix)>1:wrong[ix]=true[ix.roll(1)]
            if m.kernel:
                # Fixed local prototypes in both real and permuted query controls.
                tab=m.b.tables[j]
                it=tab.x;owner,slot=torch.where(it<m.b.n)
                item=it[owner,slot]
                vecs=true[owner]
                proto=torch.zeros(m.b.n,64,device='cuda').index_add_(0,item,vecs)
                freq=torch.zeros(m.b.n,device='cuda').index_add_(0,item,(lengths[ids[owner]]>0).float())
                proto/=(freq[:,None]+4).sqrt()
                if m.mode.startswith('trust'):
                    def reliability(query):
                        # Average match of history above the catalog mean. Scale by
                        # sqrt(length) and clip transfer on non-positive evidence.
                        dot=(query[owner]*(proto[item]-true[owner]/(freq[item,None]+4).sqrt())).sum(1)/8
                        avg=(query*proto.mean(0)).sum(1)/8
                        z=torch.zeros(len(ids),device='cuda').index_add_(0,owner,dot-avg[owner])
                        return (z/tab.lens.clamp_min(1).sqrt()).clamp(0,1)
                    tmp.append((true,wrong,proto,(reliability(true),reliability(wrong))))
                else:tmp.append((true,wrong,proto))
            else:tmp.append((true,wrong))
        result.append(tmp)
    return result
@torch.no_grad()
def assess_joint(ms,total,part,condition='real',cached=None):
    vals=[];zout={};ranks={};full={};means=[]
    for i,(m,d) in enumerate(zip(ms,dom)):
        m.eval();b=m.b
        x,y,c=b.s[part];u=b.indices[part]
        pos=(y>=0).sum(1)-1
        z=m.predict(x,u,m.encode(b.frames[3]))
        condition_i='wrong' if wrong_source(m.mode) and condition=='real' else condition
        msg=None if cached is None else cached[i]
        logits,g=m.score(z,x,u,torch.arange(len(x),device='cuda'),pos,3,msg,intervene=condition_i)
        v=logits.gather(1,c).cpu().numpy()
        vals.append(stats(v));zout[d]=v
        ranks[d]=1+(v[:,1:]>v[:,:1]).sum(1)
        target=logits.gather(1,c[:,:1])
        allv=F.pad(logits,(0,1))
        allv.scatter_(1,x,-torch.inf)
        full[d]=1+(allv[:,:-1]>target).sum(1).cpu().numpy()
        means.append(g.mean(0).tolist())
    return np.array(vals),ranks,full,means

def train(mode,seed,sets,total):
    p=folder/(mode+str(seed))
    if (p/'done.json').exists():return
    p.mkdir(exist_ok=True)
    start=time.time();torch.manual_seed(seed)
    ms=[Joint(b,mode).cuda() for b in sets]
    for m in ms[1:]:m.enc.lo_model.user_hyper_gcn_lo.load_state_dict(ms[0].enc.lo_model.user_hyper_gcn_lo.state_dict())
    if mode.startswith('fine'):
        # All training uses the matched no-communication stream checkpoint, even
        # for the external arm. Both heads and the encoder remain trainable.
        warm=torch.load(out/'transfer'/('silent'+str(seed))/'best.pt',map_location='cpu',weights_only=True)
        for m,sd in zip(ms,warm):
            m.load_state_dict({**m.state_dict(),**sd})
    def optimizer(m):
        if m.fine:return torch.optim.Adam(m.parameters(),lr=.0001)
        if not mode.startswith('steady'):return torch.optim.Adam(m.parameters(),lr=.003)
        # Conservative adaptation of the calibrated graph coefficients.
        names=('graph_head.', 'prior','temp')
        return torch.optim.Adam([{'params':[v for k,v in m.named_parameters() if k.startswith(names)],'lr':.0003},
                                 {'params':[v for k,v in m.named_parameters() if not k.startswith(names)]}],lr=.003)
    opts=[optimizer(m) for m in ms]
    best=-1;history=[];msgs={}
    initial=None
    if mode.startswith('fine'):
        vctx=messages(ms,3,total) if uses_source(mode) else None
        initial=assess_joint(ms,total,'valid',cached=vctx)[0].tolist()
        print(mode,seed,'initial validation',np.mean(initial,0),flush=True)
    for rnd in range(1,7 if mode.startswith('fine') else 26):
        cooling.cool()
        if uses_source(mode):
            # Frozen round-start source messages prevent sequential client order effects.
            msgs={j:messages(ms,j,total) for j in (1,2)}
        for i,(m,b,opt) in enumerate(zip(ms,sets,opts)):
            m.train()
            x=b.s['train'][0]
            batches=[]
            for j,(ix,targets) in enumerate(b.groups):
                for u in ix[torch.randperm(len(ix),device='cuda')].split(896):batches.append((j,u))
            for index in torch.randperm(len(batches)).tolist():
                j,u=batches[index]
                y=b.groups[j][1][u]
                opt.zero_grad(set_to_none=True)
                f=m.encode(b.frames[j])
                z=m.predict(x[u],u,f)
                row,pos=torch.where(y>=0);label=y[row,pos]
                msg=msgs[j][i] if j in msgs else None
                iv='wrong' if wrong_source(mode) else 'real'
                if m.anchored:
                    # Every position trains the neural encoder. The first eligible
                    # transition of each interval trains the full score jointly.
                    score=m.out(z[row,pos])
                    loss=F.cross_entropy(score,label)
                    if j:
                        pick=(y>=0).long().argmax(1)
                        who=torch.arange(len(u),device=x.device)
                        target=y[who,pick]
                        keep=b.tables[j].warm[target] & (pick>0)
                        if keep.any():
                            q=who[keep];t=target[keep]
                            joint,_=m.score(z,x[u],u,q,pick[keep],j,msg,t,iv)
                            loss=loss+F.cross_entropy(joint,t)
                            del joint
                else:
                    score,_=m.score(z,x[u],u,row,pos,j,msg,label,iv)
                    loss=F.cross_entropy(score,label)
                if j:loss=loss+m.aux(u,None,b.frames[j],f)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
                del score,loss,z,f
        valmsg=messages(ms,3,total) if uses_source(mode) else None
        vs=assess_joint(ms,total,'valid',cached=valmsg)[0]
        history.append(vs.tolist());val=vs.mean(0)[0]
        print(mode,seed,rnd,round(val,4),round(time.time()-start,1),round(torch.cuda.max_memory_allocated()/1e6),flush=True)
        if val>best:
            best=val;at=rnd
            torch.save([m.state_dict() for m in ms],p/'best.pt')
        elif rnd-at>=(2 if m.fine else 4):break
    for m,sd in zip(ms,torch.load(p/'best.pt',map_location='cpu',weights_only=True)):m.load_state_dict(sd)
    res=dict(method=mode,seed=seed,best=at,history=history)
    if initial is not None:res['initial_valid']=initial
    ctx=messages(ms,3,total) if uses_source(mode) else None
    for tag in ['valid','real']+(['cut','wrong'] if uses_source(mode) and not wrong_source(mode) else [])+(['flip','sym'] if mode in ('order','cross','anchor','bridge','map','time','fine','fineBridge') else []):
        val,r,full,means=assess_joint(ms,total,'valid' if tag=='valid' else 'test','real' if tag=='valid' else tag,ctx)
        res[tag]=val.tolist()
        np.savez(p/(tag+'.npz'),**r,**{'full'+d:a for d,a in full.items()})
        if tag=='real':res['gates']=means
        print(mode,seed,tag,val.mean(0).round(4),flush=True)
    res.update(seconds=time.time()-start,peakMB=torch.cuda.max_memory_allocated()/1e6)
    (p/'done.json').write_text(json.dumps(res))
if __name__=='__main__':
    torch.manual_seed(17)
    uid,_=data_all()
    sets=[dataset(uid,d) for d in dom]
    for key in sys.argv[1:]:
        name,seed=key.split(':');train(name,int(seed),sets,len(uid))
