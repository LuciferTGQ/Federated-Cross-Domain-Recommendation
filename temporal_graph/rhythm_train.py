"""Map cross-domain timing residuals to a recurrent temporal preference state."""
from memory_train import *
class Rhythm(Memory):
    def __init__(self,b,kind):
        super().__init__(b,kind)
        self.aligned=False;self.external=False
        self.dynamic=kind not in ['undirected','ordered','staticLocal','staticCross']
        self.own=kind not in ['undirected','ordered']
        self.cross=kind in ['staticCross','temporal','shuffleTime','stateTime','biasTime']
        self.interventions=['real','noNeural']
        if self.cross:self.interventions+=['cut','wrong','noInitial','noResidual']
        if self.dynamic:self.interventions+=['fixed','flip']
        v=json.loads((export/'rhythm.json').read_text())[b.domain]
        key='symmetric' if kind=='undirected' else 'forward'
        self.basis=nn.Parameter(torch.tensor(v[key]),requires_grad=False)
        self.scale=nn.Parameter(torch.tensor(v[key]))
        self.ownMap=nn.Parameter(torch.tensor(v['local']))
        self.crossMap=nn.Parameter(torch.tensor(v['extra']))
        self.initLocal=nn.Linear(6,64,bias=False)
        self.initCross=nn.Linear(6,64,bias=False)
        self.take=nn.Linear(64,1)
        nn.init.zeros_(self.take.weight);nn.init.zeros_(self.take.bias)
    def aligned_input(self,b,ids,iv):
        if not self.cross or iv=='cut':return None
        return (b.shuffled if iv=='wrong' or self.mode=='shuffleTime' else b.extra)[ids]
    def initial(self,b,ids,iv):
        if not self.own:return None
        h=self.initLocal(b.local[ids])
        ext=self.aligned_input(b,ids,iv)
        if ext is not None and iv!='noInitial' and self.mode!='biasTime':h=h+self.initCross(ext)
        return torch.tanh(h).unsqueeze(0)
    def personalize(self,b,ids,h,w,iv):
        if self.own:
            w=w+b.local[ids]@self.ownMap
            ext=self.aligned_input(b,ids,iv)
            if ext is not None and iv!='noResidual' and self.mode!='stateTime':
                w=w+(1+.5*torch.tanh(self.take(h)))*(ext@self.crossMap)
        if self.mode=='undirected':
            mask=torch.tensor([1,1,0,1,0,1,1,0,0],device=device)
            w=w*mask
        return w
    def intercept(self,scores,graph,neural,iv):
        if iv=='noNeural':return scores-neural*self.temp.clamp(.1,2)
        return scores
def panels_for(d):
    panels=[memory_panel(d,j) for j in [1,2,3]]
    panels.append(memory_panel(d,4,panels[-1].frame))
    for j,b in enumerate(panels,1):
        for k,v in np.load(flow/f'{d}{j}'/'rhythm.npz').items():setattr(b,k,torch.tensor(v))
        on_device(b)
    return panels
if __name__=='__main__':
    for d in sys.argv[1].split(','):
        panels=panels_for(d)
        for seed in map(int,sys.argv[2].split(',')):
            for kind in sys.argv[3:]:fit(d,panels,kind,seed,Rhythm)
        del panels;gc.collect()
