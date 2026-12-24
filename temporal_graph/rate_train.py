"""Feed the learned temporal preference into the recurrent state and refine end-to-end."""
from neighbor_train import *
import rate_ablate as rates
routes={'rateLocal':'sequenceLocal','rateFed':'sequenceBlend','rateCross':'cross'}
def load_panel(d,j,tag,pre=None):
    b=setup(d,j,pre)
    with np.load(bank/(tag+'_all_rates.npz')) as params:
        w={k[len(d)+1:]:torch.tensor(v,dtype=torch.float,device=device) for k,v in params.items() if k.startswith(d+'_')}
    u,b.features=rates.view_ext(d,j)
    v=rates.view_ext(d,j,'shuffled')[0]
    b.coef={k:(v if k=='crossWrong' else u)[:,:len(mat)]@mat for k,mat in w.items()}
    # Match the coefficient on local data without injecting the pooled model.
    b.coef['shrink']=.5*b.coef['sequenceLocal']
    return b
def select_routes():
    if 'shrink' in sys.argv:
        routes.clear()
        routes['rateShrink']='shrink'
class Rate(Pulse):
    def __init__(self,b,mode):
        super().__init__(b,mode)
        self.scale.requires_grad_(False)
        self.time_init=nn.Linear(20,64,bias=False)
        self.match=nn.Linear(64,20)
        nn.init.zeros_(self.match.weight);nn.init.zeros_(self.match.bias)
    def coefficients(self,b,ids,U,E,iv='real'):
        key=routes[self.mode]
        if self.mode=='rateCross' and iv in ('cut','wrong'):key='crossCut' if iv=='cut' else 'crossWrong'
        if self.mode=='rateFed' and iv=='cut':key='sequenceLocal'
        pref=b.coef[key][ids]
        x=b.x[ids];pos=b.pos[ids];row=torch.arange(len(x),device=device)
        tok=F.embedding(x,F.pad(E,(0,0,0,1)))
        init=(self.local(b.local[ids])+self.time_init(pref)).tanh()
        y=self.seq(tok,init[None])[0][row,pos]
        h=(y+tok.sum(1)/(pos+1)[:,None]+.25*U[b.ix[ids]]+.5*init).tanh()
        w=self.scale+.06*self.read(h).tanh()
        q=pref+.03*self.match(h).tanh()
        return w,q
    def run(self,b,ids,U,E,R,training,iv='real'):
        w,q=self.coefficients(b,ids,U,E,iv)
        v=torch.bmm(b.graph[ids].float(),w[:,:,None]).squeeze(-1)+torch.bmm(b.features[b.c[ids]],q[:,:,None]).squeeze(-1)
        if training:return F.cross_entropy(v,torch.zeros(len(v),device=device,dtype=torch.long))
        return v
def rate_model(b,mode,seed):
    torch.manual_seed(seed)
    model=Rate(b,mode).to(device)
    if b.domain in names:
        for m in model.enc.modules():
            if isinstance(m,hc.GraphConvolution):m.forward=MethodType(graph_layer,m)
    return model
if __name__=='__main__':
    select_routes()
    for tag,domains in [('douban',dom),('expanded',names)]:
        if tag not in sys.argv:continue
        data=[[load_panel(d,j,tag) for j in (1,2,3)] for d in domains]
        for seed in seeds:
            for mode in routes:
                train(data,mode,seed,tag,rate_model)
                gc.collect()
        del data;gc.collect();torch.cuda.empty_cache()
