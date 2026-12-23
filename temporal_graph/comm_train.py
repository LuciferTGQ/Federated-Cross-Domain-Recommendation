"""Common-random-number communication controls for the direct sequence model."""
from hcdr_seq import *

@torch.no_grad()
def sync(ms,sets,ww,total,mode):
    if mode in ('silent','filters'):
        if mode=='filters':exchange(ms,ww,('enc.lo_model.user_hyper_gcn_lo.',))
        # Only count eligible rows to replay the teacher RNG draw. No representation passed.
        result=[[None]*3 for _ in ms]
        for j in (1,2):
            n=torch.zeros(total,device='cuda')
            for b in sets:n[b.gids[b.frames[j][3]]]+=1
            for b,q in zip(sets,result):q[j]=(None,n[b.gids]>1)
        return result
    if mode=='permute':
        result=aggregate(ms,sets,ww,total,'stream')
        # Permute the cross-domain component within identical activity masks.
        for j in (1,2):
            group=torch.zeros(total,device='cuda',dtype=torch.long)
            den=torch.zeros(total,device='cuda')
            for i,(b,w) in enumerate(zip(sets,ww)):
                ids=b.gids[b.frames[j][3]]
                group[ids]+=2**i
                den[ids]+=float(w)
            for i,(m,b,q,w) in enumerate(zip(ms,sets,result,ww)):
                a,v,r,mask,_=b.frames[j]
                val,keep=q[j]
                own=m.enc.graph_convolution_lo(a,v,r)*float(w)/den[b.gids,None].clamp_min(1e-6)
                rem=val-own
                for k in range(1,2**len(sets)):
                    ix=torch.where((group[b.gids]==k)&mask&keep)[0]
                    if len(ix)>1:val[ix]=own[ix]+rem[ix.roll(1)]
        return result
    if mode in ('twin','fedseq','utility'):
        if mode=='fedseq':exchange(ms,ww,('seq.',))
        if mode=='utility':targeted(ms,sets,ww)
        return [None]*len(ms)
    raise ValueError(mode)

@torch.enable_grad()
def targeted(ms,sets,ww):
    # First-order receiving-client gain along the direction from its own
    # post-local GRU to a source GRU. Probe only past training transitions.
    from torch.nn.utils import parameters_to_vector,vector_to_parameters
    theta=torch.stack([parameters_to_vector(m.seq.parameters()).detach() for m in ms])
    new=[]
    for i,(m,b) in enumerate(zip(ms,sets)):
        m.eval()
        m.seq.train()  # cuDNN needs saved states for backward; one layer, no GRU dropout.
        ix,y=b.groups[2]
        start=(len(m.log_weights)*256)%len(ix)
        u=ix.roll(-start)[:256]
        x=b.s['train'][0][u]
        with torch.no_grad():feat=m.encode(b.frames[2])
        z=m.predict(x,u,feat)
        ok=y[u]>=0
        loss=F.cross_entropy(m.logits(z,x,*ok.nonzero(as_tuple=True),2),y[u][ok])
        g=torch.cat([t.reshape(-1) for t in torch.autograd.grad(loss,tuple(m.seq.parameters()))])
        benefit=-(theta-theta[i])@g
        weights=torch.tensor(ww,device=g.device,dtype=g.dtype)*(benefit>0)
        weights[i]=1-weights.sum()
        new.append(weights@theta)
        m.log_weights.append([benefit.tolist(),weights.tolist()])
    for m,v in zip(ms,new):vector_to_parameters(v,m.seq.parameters())

def train(kind,seed,sets,total):
    path=out/'transfer'/(kind+str(seed))
    if (path/'done.json').exists():return
    path.mkdir(exist_ok=True,parents=True)
    start=time.time()
    torch.manual_seed(seed)
    ms=[SeqHCDR(b,'stream').cuda() for b in sets]
    for m in ms[1:]:m.enc.lo_model.user_hyper_gcn_lo.load_state_dict(ms[0].enc.lo_model.user_hyper_gcn_lo.state_dict())
    if kind in ('twin','fedseq','utility'):
        for m in ms[1:]:m.seq.load_state_dict(ms[0].seq.state_dict())
    for m in ms:m.log_weights=[]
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
        teachers=sync(ms,sets,w/w.sum(),total,kind)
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
    if kind=='utility':res.update(gain_weights=[m.log_weights for m in ms])
    res.update(seconds=time.time()-start,peakMB=torch.cuda.max_memory_allocated()/1e6)
    (path/'done.json').write_text(json.dumps(res,indent=1))
if __name__=='__main__':
    torch.manual_seed(17)
    uid,_=data_all()
    sets=[build(uid,d) for d in dom]
    for key in sys.argv[1:]:
        name,seed=key.split(':')
        train(name,int(seed),sets,len(uid))
