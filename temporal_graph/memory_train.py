"""A trainable hidden state of outgoing edge masses, controlled by a GRU and source alignment."""
from flow_train import *
def memory_panel(d,j,frame=None):
    b=load(d,j,frame)
    p=flow/f'{d}{j}'
    b.memory=np.load(p/'memory.npy',mmap_mode='r')
    b.calendar=np.load(p/'time.npy',mmap_mode='r')
    b.support=torch.tensor(np.load(p/'support.npy'))
    # Matching wrong-user controls remove the true account's own contribution too.
    t=times[j]
    a=rolling(d) if j==4 else {k:[q for q in v if q[1]<t] for k,v in train[d].items()}
    freq=np.bincount([i for v in a.values() for i,_ in v],minlength=b.n)
    b.wrongSupport=torch.zeros_like(b.support)
    ii,jj=torch.where(b.x<b.n)
    it=b.x[ii,jj]
    leave=b.proto[it]-b.v[ii]/torch.as_tensor(np.sqrt(freq[it.numpy()]+4),dtype=torch.float)[:,None,None]
    b.wrongSupport[ii,jj]=torch.clamp(8*(leave*b.swap[ii]).sum(2),-3,3)
    return b
class Memory(Flow):
    def __init__(self,b,kind):
        super().__init__(b,kind)
        self.dynamic=kind!='clock'
        self.aligned=kind in ['align','pair','swapTrain']
        self.external=kind in ['align','add','swapTrain']
        self.interventions=['real']
        if self.dynamic:self.interventions.extend(['fixed','flip'])
        if self.external or self.aligned:self.interventions.extend(['cut','wrong','noAlign','noScore'])
        self.scale=nn.Parameter(torch.tensor(json.loads((export/'calendar.json').read_text())[b.domain]))
        self.edge=nn.Linear(64,9)
        nn.init.zeros_(self.edge.weight);nn.init.zeros_(self.edge.bias)
        self.forget=nn.Linear(64,1)
        nn.init.zeros_(self.forget.bias)
        self.attn=nn.Parameter(torch.ones(2)*.25)
    def embedding(self,b,flip=False):
        return self.encode(b.frame)
    def run(self,b,ids,U,E,train=False,iv='real'):
        x=b.x[ids];user=b.ix[ids];pos=b.pos[ids];row=torch.arange(len(ids),device=device)
        tok=F.dropout(F.embedding(x,F.pad(E,(0,0,0,1))),.2,self.training)
        wrong=iv=='wrong' or self.mode=='swapTrain'
        evidence=(b.wrongSupport if wrong else b.support)[ids]
        active=self.aligned and iv not in ['cut','noAlign']
        valid=x<b.n
        att=(evidence*self.attn).sum(2) if active else torch.zeros_like(x,dtype=torch.float)
        # An aligned source changes the input trajectory, even with no additional item score.
        gain=1+.5*att.tanh()
        tok=tok*gain[:,:,None]
        start=self.initial(b,ids,iv) if hasattr(self,'initial') else None
        r=self.seq(tok,start)[0]
        h=tok.sum(1)/(pos+1)[:,None]+self.mix_logit.sigmoid()*r[row,pos]+.25*U[user]
        # Prefix state is updated when a new item arrives. The later segment gets a
        # learned relative mass while sum of the weights over visible tokens is fixed.
        a=torch.arange(x.size(1),device=device)[None,:]
        earlier=a<((pos+1)//2)[:,None]
        later=(~earlier)&valid
        signal=(self.forget(r).squeeze(2)+att)
        def mean(mask):return (signal*mask).sum(1)/mask.sum(1).clamp(min=1)
        decay=.8*torch.sigmoid(mean(later)-mean(earlier))
        decay=decay*(pos>0)
        if iv=='fixed' or not self.dynamic:decay=decay*0
        if train:
            cand=b.c[ids];neural=(self.out.weight[cand]*h[:,None]).sum(-1)+self.out.bias[cand]
        else:neural=self.out(h)
        def table(z):return take(z,ids)
        G=table(b.readout);T=table(b.calendar)
        full=G[:,:,2].expm1()
        recent=table(b.memory)[:,:,int(iv=='flip')]
        # Attenuate the early segment. For reversal only replace the later messages.
        norm=1-decay*earlier.sum(1)/(pos+1)
        memory=((1-decay[:,None])*full+decay[:,None]*recent)/norm[:,None]
        forward=torch.log1p(memory)
        weights=self.scale*(1+.5*torch.tanh(self.edge(h)))
        if hasattr(self,'personalize'):weights=self.personalize(b,ids,h,weights,iv)
        graph=torch.cat([G[:,:,:2],forward[:,:,None],G[:,:,3:],T],2)
        scores=neural*self.temp.clamp(.1,2)+torch.bmm(graph,weights[:,:,None]).squeeze(-1)
        if self.external and iv not in ['cut','noScore']:
            msg=(b.swap if wrong else b.v)[ids]
            transfer=(1+.5*torch.tanh(self.reliability(h)))*self.coeff
            for k in range(2):
                pred=msg[:,k]@b.proto[:,k].T
                if train:pred=pred.gather(1,cand)
                scores=scores+8*pred*transfer[:,k:k+1]
        if hasattr(self,'intercept'):scores=self.intercept(scores,graph,neural,iv)
        if train:
            y=torch.zeros(len(x),dtype=torch.long,device=device)
            return F.cross_entropy(scores,y)+.25*F.cross_entropy(neural,y)
        i,j=torch.where(valid);scores[i,x[i,j]]=-torch.inf
        return scores
if __name__=='__main__':
    for d in sys.argv[1].split(','):
        panels=[memory_panel(d,j) for j in [1,2,3]]
        panels.append(memory_panel(d,4,panels[-1].frame))
        panels=[on_device(b) for b in panels]
        for seed in map(int,sys.argv[2].split(',')):
            for kind in sys.argv[3:]:fit(d,panels,kind,seed,Memory)
        del panels;gc.collect()
