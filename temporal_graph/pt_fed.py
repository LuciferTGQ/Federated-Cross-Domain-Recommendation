"""Federate a recurrent preference layer, using a domain-normalized item space.
Only client gradients of this head and aligned user evidence are exchanged.
"""
from pt_checkyear import *
from relation_edges import data as domain_data

def cohort(tag,d,j,h):
    # Item coordinates are normalized by the distribution of observed events at the current cutoff.
    n=h.shape[1];count=h.sum(0).A1;prob=count/count.sum()
    if j==5:
        p=store/tag/(d+'5')/'q.npz';q=np.load(p)
        trend,burst=q['trend'],q['fast']
    elif tag=='expanded':
        q=np.load(Path('private/expanded-encoder')/(d+str(j))/'queries.npz')
        trend,burst=q['trend'],q['fast']
    else:
        a=old/'flow'/(d+str(j));v=np.load(a/'time.npy',mmap_mode='r')
        if j>2:trend,burst=v[0,:,:2].astype('f').T
        else:
            ix=np.load(a/'panel.npz')['c'].ravel()
            ab=np.zeros((n,2),'f');ab[ix]=v[:,:,:2].reshape(-1,2)
            trend,burst=ab.T
    x=np.stack([np.log1p(count),trend,burst],1)
    x-=prob@x
    x=(x/np.sqrt(prob@(x*x)).clip(.2)).clip(-3,3)
    r=h@x/np.maximum(np.diff(h.indptr)[:,None],1)
    return gpu(x.astype('f')),r.astype('f')

def contexts(tag,bs):
    view={}
    for b in bs:
        h4=rolling_history(b.domain,b.gids.cpu().numpy(),tag=='expanded')
        h5=sp.load_npz(store/tag/(b.domain+'5')/'h.npz')
        for j,h in enumerate(b.h[1:4]+[h4,h5],1):
            view[b.domain,j]=cohort(tag,b.domain,j,h)
    return view

def build_context(q,b,view,kind):
    d=b.domain;j=q.idx
    info=[]
    for s in q.names:
        folder=(out if j<5 else store)/b.tag/(d+str(j))
        z=np.load(folder/(s+'ids.npz'))
        rows=z['a'];u=z['b']
        if kind=='swap':u=u[z['p']]
        a=np.zeros((len(b.gids),4),'f')
        a[rows,:3]=view[s,j][1][u];a[rows,3]=1.
        info.append(gpu(a)[q.user])
    return torch.stack(info,1)
@torch.no_grad()
def obtain(b,m,j,ctx,center,a):
    q=inputs(b,j) if j<5 else current_data(b)
    if j==5:q.names=np.load(q.path/'sources.npy').tolist()
    q.pos=(q.x<b.n).sum(1)-1
    q.items=ctx[b.domain,j][0]
    q.tokens=F.embedding(q.x,F.pad(q.items,(0,0,0,1)))
    q.data={k:evidence(b,q,k) for k in ['real','swap']}
    for k,e in q.data.items():e.external=build_context(q,b,ctx,k)
    if j==3:make_valid(m,b,q,center,a)
    return q

class SequenceTrust(nn.Module):
    # Three item coordinates, two properties of the prefix, five aligned-domain inputs.
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.rnn=nn.GRU(10,12,batch_first=True)
        self.read=nn.Linear(12,3)
        self.gate=nn.Linear(12+4+6,1)
        self.log_rate=nn.Parameter(torch.tensor(-2.))
        nn.init.zeros_(self.read.weight);nn.init.zeros_(self.read.bias)
        nn.init.zeros_(self.gate.weight);nn.init.zeros_(self.gate.bias)
    def forward(self,q,sl,override=None):
        k='swap' if (self.mode=='permuted' or override=='swap') else 'real'
        e=q.data[k]
        active=self.mode not in ('local','fed','flat') and override!='cut'
        tokens=q.tokens[sl];pos=q.pos[sl]
        steps=torch.arange(tokens.size(1),device='cuda')[None,:]
        # Mean external taste and per-step item support are available only at the cutoff.
        context=e.external[sl];mask=context[:,:,3:]
        mean=context.sum(1)/mask.sum(1).clamp_min(1)
        rel=e.history[sl]
        aux=torch.cat([mean[:,None,:3].expand(-1,tokens.shape[1],-1),rel.mean(-1,keepdim=True),rel.amax(-1,keepdim=True)],2)
        if not active:aux=0*aux
        lens=(steps.expand(len(pos),-1)+1).float()
        local=torch.stack([lens.log()/2-1, (steps/(1+pos[:,None]))],2)
        t=torch.cat([tokens,local,aux],2)
        if override=='reverse':
            loc=(pos[:,None]-steps).clamp_min(0)
            t[:,:,:3]=tokens.gather(1,loc[:,:,None].expand(-1,-1,3))
            t[:,:,5:]=aux.gather(1,loc[:,:,None].expand(-1,-1,5))
        h=self.rnn(t)[0][torch.arange(len(pos),device='cuda'),pos]
        beta=.4*self.read(h).tanh()
        features=torch.cat([h[:,None,:].expand(-1,2,-1),context,e.info[sl]],2)
        strength=self.log_rate+self.gate(features).squeeze(-1)*float(active)
        a=strength.sigmoid()
        if self.mode in ('local','fed','profile') or override in ['cut','novote']:a=0*a
        return beta,a,k

def train_loss(net,q,sl):
    r,a,k=net(q,sl)
    scores=q.base[sl]+torch.bmm(q.items[q.c[sl]],r.unsqueeze(-1)).squeeze(2)
    for i,v in enumerate(q.data[k].target):scores=scores+a[:,i:i+1]*v[sl]
    loss=F.cross_entropy(scores,torch.zeros(len(scores),device='cuda',dtype=torch.long))
    return loss+.004*r.square().sum(1).mean()+.002*a.square().sum(1).mean(),loss.detach()

def train_federated(blocks,mode,seed):
    # Synchronous single gradient step per round (FedSGD with server Adam).
    # Per-client losses are evaluated independently. Only gradient tensors and scalar losses leave it.
    torch.manual_seed(seed)
    net=SequenceTrust(mode).cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.026,weight_decay=.05)
    history=[];best=np.inf;at=0
    params=list(net.parameters())
    for rnd in range(1,33):
        summed=[torch.zeros_like(p) for p in params];losses=[]
        for rows in blocks:
            optimizer.zero_grad(set_to_none=True)
            scale=sum(len(q.x) for q in rows[:2]);cost=0.
            for q in rows[:2]:
                for start in range(0,len(q.x),3072):
                    sl=slice(start,start+3072);w=len(q.x[sl])/scale
                    obj,loss=train_loss(net,q,sl)
                    (obj*w).backward();cost+=loss*w
            for g,param in zip(summed,params):
                if param.grad is not None:g.add_(param.grad,alpha=1/len(blocks))
            losses.append(float(cost))
        for p,g in zip(params,summed):p.grad=g
        torch.nn.utils.clip_grad_norm_(params,1.)
        optimizer.step()
        with torch.no_grad():
            val=[]
            for rows in blocks:
                q=rows[2]
                loss=sum(train_loss(net,q,sl)[1]*len(q.x[sl]) for sl in [slice(i,i+1536) for i in range(0,len(q.x),1536)])
                val.append(float(loss/len(q.x)))
        history.append([losses,val])
        if np.mean(val)<best-1e-6:best=np.mean(val);at=rnd;state=deepcopy(net.state_dict())
        elif rnd-at>=6:break
    net.load_state_dict(state)
    return net.eval(),dict(round=at,epochs=len(history),best=float(best),curve=history,parameters=sum(p.numel() for p in params))

@torch.no_grad()
def eval_models(m,b,q,center,coef,nets):
    hold=q.idx==5
    track=defaultdict(list);params=defaultdict(list)
    part='later' if hold else 'test'
    for sl,z in predict_batches(m,b,part):
        t=later_prior(b,part,sl) if hold else full_prior(b,part,sl)
        anchor=t+coef*(z-center)
        def add(name,v):track[name].append(ranks(v,q.x[sl],q.c[sl]))
        add('base',anchor)
        signals={k:list(lift(e,sl)) for k,e in q.data.items()}
        for name,net in nets.items():
            variants=[None]
            if name=='both':variants+=['swap','cut','novote','reverse']
            for interv in variants:
                r,a,k=net(q,sl,interv)
                s=anchor+r@q.items.T
                for i,v in enumerate(signals[k]):s.addcmul_(v,a[:,i:i+1])
                label=name+('_'+interv if interv else '')
                add(label,s)
                if name=='both' and not interv:
                    params['weights'].append(a.cpu().numpy())
                    params['taste'].append(r.cpu().numpy())
                    add('no_network',s-coef*(z-center))
    rows={k:np.concatenate(v,1) for k,v in track.items()}
    scores={k:metrics(v).mean(1).tolist() for k,v in rows.items()}
    rows.update({k:np.concatenate(v) for k,v in params.items()})
    rows['id']=b.gids[q.user].cpu().numpy()
    rows['overlap']=(q.data['real'].external[:,:,3].sum(1)>0).cpu().numpy()
    return rows,scores
def training(tag,seed):
    root=store/tag/str(seed)
    dest=dst/f'{tag}_fed{seed}.json'
    if (root/'fed5.npz').exists() and dest.exists():return
    t=time.time();big=tag=='expanded'
    bs,_=ready(big)
    _,ms,_=load(bs,big,'recent_silent',seed)
    coeff=json.loads((pub/f'{tag}_recent_silent_{seed}_rolling.json').read_text())['coeff']
    torch.cuda.reset_peak_memory_stats()
    ctx=contexts(tag,bs)
    centers=[train_center(m,b) for m,b in zip(ms,bs)]
    blocks=[[obtain(b,m,j,ctx,ctr,coeff[b.domain]['local']) for j in (1,2,3)] for b,m,ctr in zip(bs,ms,centers)]
    arms=['local','fed','profile','flat','both','permuted']
    result=dict(seed=seed,dataset=tag,training={},eval={})
    models=[{} for b in bs]
    for arm in arms:
        for i,b in enumerate(bs):
            if arm!='local' and i:break
            name=arm+'_'+b.domain if arm=='local' else arm
            net,info=train_federated([blocks[i]] if arm=='local' else blocks,arm,seed)
            result['training'][name]=info
            torch.save(net.state_dict(),root/('fed_'+name+'.pt'))
            for ix,bank in enumerate(models):
                if arm!='local' or i==ix:bank[arm]=net
            print(tag,seed,name,info['round'],round(info['best'],6),int(time.time()-t),flush=True)
    del blocks;gc.collect()
    for j in (4,5):
        rec={};outputs={}
        for b,m,ctr,nets in zip(bs,ms,centers,models):
            d=b.domain;m.requires_grad_(False)
            a=coeff[d]['local'];q=obtain(b,m,j,ctx,ctr,a)
            tmp,outputs[d]=eval_models(m,b,q,ctr,a,nets)
            rec.update({d+'/'+k:v for k,v in tmp.items()})
            del q
        np.savez(root/f'fed{j}.npz',**rec)
        macro={k:np.mean([v[k] for v in outputs.values()],axis=0).tolist() for k in outputs[d]}
        print(tag,seed,j,{k:round(v[1][0],5) for k,v in macro.items()},int(time.time()-t),flush=True)
        result['eval'][j]=dict(test=outputs,macro=macro)
    result.update(seconds=time.time()-t,MB=torch.cuda.max_memory_allocated()/1e6)
    dest.write_text(json.dumps(result,indent=1))
if __name__=='__main__':
    for key in sys.argv[1:]:
        tag,r=key.split(':');training(tag,int(r));gc.collect()
