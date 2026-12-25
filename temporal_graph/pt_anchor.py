"""Train cross-domain attention inside the sequence readout, preserving the local path exactly when cut."""
from pt_checkyear import *

class Anchor(nn.Module):
    def __init__(self,m,arm):
        super().__init__()
        self.arm=arm
        self.rnn=nn.GRU(66,64,batch_first=True).cuda()
        with torch.no_grad():
            for name,p in m.seq.named_parameters():
                v=getattr(self.rnn,name)
                if name=='weight_ih_l0':
                    v[:,:64].copy_(p)
                    nn.init.normal_(v[:,64:],0,.05)
                else:v.copy_(p)
        self.offset=nn.Parameter(torch.full((2,),-1.8))
        self.read=nn.Linear(6,1,bias=False)
        self.user=nn.Linear(64,2,bias=False)
        self.focus=nn.Linear(64,2)
        nn.init.zeros_(self.read.weight);nn.init.normal_(self.user.weight,std=.02)
        nn.init.zeros_(self.focus.weight);nn.init.constant_(self.focus.bias,.5)
    def forward(self,m,q,e,sl,switch='on'):
        tok=q.tokens[sl]
        msg=e.history[sl]
        step=q.pos[sl]
        ix=torch.arange(len(tok),device='cuda')
        h=self.rnn(torch.cat([tok,msg],-1))[0]
        final=h[ix,step]
        strength=self.offset.expand(len(tok),-1)
        if self.arm!='scalar':
            strength=strength+self.read(e.info[sl]).squeeze(-1)+self.user(final)/8.
        g=torch.sigmoid(strength)
        if self.arm=='scalar' or switch in ('vote_only','cut'):
            delta=torch.zeros_like(final)
        else:
            # Learn whether support favors a past event. Subtract the same temporal readout without it.
            dist=step[:,None]-torch.arange(tok.size(1),device='cuda')
            base=(-.34657359*dist).masked_fill(dist<0,-torch.inf)
            tilt=(torch.tanh(self.focus(h))*msg).sum(-1)
            w=(base+tilt).softmax(1)-base.softmax(1)
            delta=2*torch.bmm(w[:,None,:],F.normalize(tok,dim=-1)).squeeze(1)
        if self.arm=='state' or switch in ('state_only','cut'):g=g*0
        return delta,g

def main(tag,seed,thin=False):
    code='short' if thin else 'anch'
    series='short' if thin else 'anchor'
    start=time.time()
    root=store/tag/str(seed);dest=dst/f'{tag}_{series}{seed}.json'
    if dest.exists() and (root/f'{code}5.npz').exists():return
    bs,_=ready(tag=='expanded')
    _,ms,_=load(bs,tag=='expanded','recent_silent',seed)
    coeff=json.loads((pub/f'{tag}_recent_silent_{seed}_rolling.json').read_text())['coeff']
    result=dict(training={},eval={});save={4:{},5:{}};stats={4:{},5:{}}
    for b,m in zip(bs,ms):
        m.requires_grad_(False);d=b.domain
        ctr=train_center(m,b);a=coeff[d]['local']
        blocks=[]
        for j in [1,2,3]:
            q=inputs(b,j)
            if not thin:q.path=store/'rich'/tag/(d+str(j))
            embedding(q,m,m.encode(b.frames[j]))
            q.data={k:evidence(b,q,k) for k in ['real','swap']}
            if j==3:make_valid(m,b,q,ctr,a)
            blocks.append(q)
        nets={};result['training'][d]={}
        for arm in ['scalar','joint','scramble','state']:
            net,rec=fit_net(m,b,blocks[:2],blocks[2],arm,seed,network=Anchor,gate_lr=.01)
            torch.save(net.state_dict(),root/f'{d}_{code}_{arm}.pt')
            nets[arm]=net
            result['training'][d][arm]=rec
        del blocks
        for j,part in [(4,'test'),(5,'later')]:
            q=inputs(b,4) if j==4 else current_data(b)
            if not thin:q.path=store/'rich'/tag/(d+str(j))
            embedding(q,m,m.encode(b.frames[3]))
            q.data={k:evidence(b,q,k) for k in ['real','swap']}
            rec,v=evaluate_all(m,b,q,ctr,a,nets,part,
                               prior_fn=full_prior if j==4 else later_prior)
            save[j].update({d+'/'+k:z for k,z in rec.items()})
            stats[j][d]=v
            print(tag,seed,d,j,round(v['joint'][1][0],5),round(v['base'][1][0],5),int(time.time()-start),flush=True)
            del q
    for j in [4,5]:
        np.savez(root/f'{code}{j}.npz',**save[j])
        macro={k:np.mean([r[k] for r in stats[j].values()],0).tolist() for k in v}
        result['eval'][j]=dict(test=stats[j],macro=macro)
        print(tag,seed,j,{k:round(v[1][0],5) for k,v in macro.items()},flush=True)
    result['seconds']=time.time()-start
    dest.write_text(json.dumps(result,indent=1))
if __name__=='__main__':
    for key in sys.argv[1:]:
        tag,r,*mode=key.split(':');main(tag,int(r),mode==['short']);gc.collect()
