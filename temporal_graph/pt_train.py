"""Second-stage sequence training. Fit the recurrent layer and transfer weights on train events only."""
from pt_signals import *
from copy import deepcopy

def inputs(b,j):
    p=store/b.tag/(b.domain+str(j))
    q=np.load(p/'q.npz')
    return SimpleNamespace(x=gpu(q['x']).long(),c=gpu(q['c']).long(),user=gpu(q['ids']).long(),
        names=list(q['names']),base=gpu(q['t']).float(),path=p,idx=j)

def evidence(b,q,kind):
    seq=[];feat=[];target=[]
    for i in range(2):
        path=q.path/f'{i}_{kind}.npz'
        with np.load(path) as z:
            seq.append(gpu(z['seq']))
            feat.append(gpu(z['features']))
            if q.idx<3:
                target.append(gpu(z['lift']))
            else:
                m=sp.csr_matrix((z['values'],z['index'],z['offset']),shape=(len(q.x),b.n))
                target.append((m,gpu(z['confidence']),gpu(z['pi'])))
    return SimpleNamespace(history=torch.stack(seq,2),info=torch.stack(feat,1),target=target)

def lift(e,sl):
    for w in e.target:
        if torch.is_tensor(w):yield w[sl]
        else:
            matrix,mass,prior=w
            prior=mass[sl,None]*prior[None,:]
            yield gpu(matrix[sl].toarray())-torch.log1p(prior/(.001+prior))

class Joint(nn.Module):
    def __init__(self,m,arm):
        super().__init__()
        self.arm=arm
        self.rnn=nn.GRU(66,64,batch_first=True).cuda()
        with torch.no_grad():
            for name,p in m.seq.named_parameters():
                v=getattr(self.rnn,name)
                if name=='weight_ih_l0':
                    v[:,:64].copy_(p);v[:,64:].zero_()
                else:v.copy_(p)
        self.offset=nn.Parameter(torch.full((2,),-1.8))
        self.read=nn.Linear(6,1,bias=False)
        self.user=nn.Linear(64,2,bias=False)
        nn.init.zeros_(self.read.weight);nn.init.zeros_(self.user.weight)
    def forward(self,m,q,e,sl,switch='on'):
        seq=q.tokens[sl];step=q.pos[sl];r=torch.arange(len(seq),device='cuda')
        message=e.history[sl]
        if self.arm in ['control','scalar','gate'] or switch in ['cut','vote_only']:
            message=message*0
        h=self.rnn(torch.cat([seq,message],2))[0][r,step]
        amount=self.offset.expand(len(seq),2)
        if self.arm in ['joint','gate','scramble']:
            amount=amount+self.read(e.info[sl]).squeeze(-1)+self.user(h)
        weight=torch.sigmoid(amount)
        if self.arm in ['control','state'] or switch in ['cut','state_only']:
            weight=0*weight
        # Residual has the same readout and norm for the independent training arm.
        return .2*(h-q.initial[sl]),weight

@torch.no_grad()
def embedding(q,m,f):
    items=f[1]
    q.tokens=F.embedding(q.x,F.pad(items,(0,0,0,1)))
    q.pos=(q.x<len(items)).sum(1)-1
    q.initial=torch.cat([m.seq(s)[0] for s in q.tokens.split(512)])[torch.arange(len(q.x),device='cuda'),q.pos]

def calc_val(net,q,m,e,W):
    with torch.no_grad():
        z=[]
        for start in range(0,len(q.x),512):
            sl=slice(start,start+512)
            delta,g=net(m,q,e,sl)
            s=q.base[sl]+torch.einsum('nh,nkh->nk',delta,W[q.c[sl]])
            s+=sum(g[:,i:i+1]*v[sl] for i,v in enumerate(e.target))
            z.append(s)
        t=torch.cat(z)
        loss=F.cross_entropy(t,torch.zeros(len(t),dtype=torch.long,device='cuda'))
        return [float(loss),float((100/(1+(t>t[:,:1]).sum(1))).mean())]

def fit_net(m,b,train,va,arm,seed,network=Joint,gate_lr=.02):
    torch.manual_seed(seed)
    net=network(m,arm).cuda()
    optim=torch.optim.AdamW([{'params':net.rnn.parameters(),'lr':.0008},
                            {'params':[v for n,v in net.named_parameters() if not n.startswith('rnn.')],'lr':gate_lr}],weight_decay=.02)
    W=F.normalize(m.out.weight.detach(),dim=1)
    best=float('inf');record=[];checkpoint=None
    rng=np.random.default_rng(seed)
    kind='swap' if arm=='scramble' else 'real'
    for epoch in range(1,13):
        total=0;n=0
        sets=[]
        for q in train:
            parts=gpu(rng.permutation(len(q.x))).split(512)
            sets.extend((q,i) for i in parts)
        for ix in rng.permutation(len(sets)):
            q,sl=sets[ix];e=q.data[kind]
            optim.zero_grad(set_to_none=True)
            delta,g=net(m,q,e,sl)
            scores=q.base[sl]+torch.einsum('nh,nkh->nk',delta,W[q.c[sl]])
            scores+=sum(g[:,i:i+1]*v[sl] for i,v in enumerate(e.target))
            ce=F.cross_entropy(scores,torch.zeros(len(sl),device='cuda',dtype=torch.long))
            loss=ce+.002*delta.square().sum(1).mean()+.004*g.square().mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);optim.step()
            total+=float(ce.detach())*len(sl);n+=len(sl)
        a=calc_val(net,va,m,va.data[kind],W)
        record.append([total/n]+a)
        if a[0]<best-1e-6:best=a[0];at=epoch;checkpoint=deepcopy(net.state_dict())
        elif epoch-at>=3:break
    net.load_state_dict(checkpoint);net.eval()
    return net,dict(best=at,validation=best,curve=record,history_input_norm=float(net.rnn.weight_ih_l0[:,64:].detach().norm()),hidden_update_norm=float((net.rnn.weight_hh_l0-m.seq.weight_hh_l0).detach().norm()))

@torch.no_grad()
def make_valid(m,b,q,center,coef):
    q.base=torch.cat([time_prior(b,'valid',sl)+coef*(z-center).gather(1,q.c[sl]) for sl,z in predict_batches(m,b,'valid')])
    for e in q.data.values():
        e.target=[torch.cat([y.gather(1,q.c[sl]) for sl,y in slices(e,k,len(q.x))]) for k in range(2)]
def slices(e,k,n):
    a,p,t=e.target[k]
    for i in range(0,n,256):
        sl=slice(i,i+256);z=p[sl,None]*t[None,:]
        yield sl,gpu(a[sl].toarray())-torch.log1p(z/(.001+z))

@torch.no_grad()
def evaluate_all(m,b,q,center,coef,nets,mode='test',prior_fn=None):
    if prior_fn is None:prior_fn=full_prior
    W=F.normalize(m.out.weight.detach(),dim=1);track=defaultdict(list);gates=defaultdict(list)
    for sl,z in predict_batches(m,b,mode):
        baseline=prior_fn(b,mode,sl)+coef*(z-center)
        def add(name,y):
            track[name].append(ranks(y,q.x[sl],q.c[sl]))
        add('base',baseline)
        targets={t:list(lift(e,sl)) for t,e in q.data.items()}
        for name,net in nets.items():
            choices=[('swap' if name=='scramble' else 'real','on','')]
            if name=='joint':choices.extend([('real','cut','_cut'),('swap','on','_swap'),('real','state_only','_hidden'),('real','vote_only','_votes')])
            for kind,t,suffix in choices:
                delta,a=net(m,q,q.data[kind],sl,t)
                score=baseline+delta@W.T
                for k,v in enumerate(targets[kind]):score.addcmul_(a[:,k:k+1],v)
                add(name+suffix,score)
                if suffix=='':gates[name].append(a.cpu().numpy())
    rec={k:np.concatenate(v,axis=1) for k,v in track.items()}
    stats={k:metrics(v).mean(1).tolist() for k,v in rec.items()}
    rec.update({k+'_weights':np.concatenate(v) for k,v in gates.items()})
    rec['id']=b.gids[q.user].cpu().numpy()
    rec['overlap']=(q.data['real'].info[:,:,1].sum(1)>0).cpu().numpy()
    return rec,stats

def run(tag,seed):
    start=time.time()
    dest=dst/f'{tag}_train{seed}.json'
    root=store/tag/str(seed);root.mkdir(exist_ok=True,parents=True)
    if dest.exists() and (root/'results.npz').exists():return
    big=tag=='expanded';bs,_=ready(big)
    _,ms,meta=load(bs,big,'recent_silent',seed)
    coeff=json.loads((pub/f'{tag}_recent_silent_{seed}_rolling.json').read_text())['coeff']
    torch.cuda.reset_peak_memory_stats()
    save={};result=dict(dataset=tag,seed=seed,fit={},test={},arms=['control','scalar','joint','gate','state','scramble'])
    for m,b in zip(ms,bs):
        d=b.domain
        m.requires_grad_(False)
        center=train_center(m,b);a=coeff[d]['local']
        train=[];result['fit'][d]={}
        for j in [1,2,3,4]:
            q=inputs(b,j)
            embedding(q,m,m.encode(b.frames[min(j,3)]))
            q.data={name:evidence(b,q,name) for name in ['real','swap']}
            if j<3:train.append(q)
            elif j==3:
                valid=q;make_valid(m,b,q,center,a)
            else:test=q
        nets={}
        for name in result['arms']:
            net,info=fit_net(m,b,train,valid,name,seed)
            nets[name]=net;result['fit'][d][name]=info
            torch.save(net.state_dict(),root/(d+'_'+name+'.pt'))
            print(d,name,info['best'],round(info['validation'],6),round(time.time()-start,1),flush=True)
        rec,stats=evaluate_all(m,b,test,center,a,nets)
        result['test'][d]=stats
        save.update({d+'/'+k:v for k,v in rec.items()})
        print(d,tag,seed,{k:round(v[1][0],5) for k,v in stats.items()},flush=True)
        del q,test,valid,train,nets,center
    result['macro']={k:np.mean([v[k] for v in result['test'].values()],axis=0).tolist() for k in stats}
    result.update(seconds=time.time()-start,MB=torch.cuda.max_memory_allocated()/1e6)
    np.savez(root/'results.npz',**save)
    dest.write_text(json.dumps(result,indent=1))
    print(tag,seed,'full',{k:round(v[1][0],5) for k,v in result['macro'].items()},int(time.time()-start),flush=True)
if __name__=='__main__':
    for key in sys.argv[1:]:
        tag,r=key.split(':');run(tag,int(r));gc.collect()
