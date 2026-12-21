from features import *
from scipy.stats import rankdata
grid=[0.,.05,.1,.25,.5,1.,2.,4.]
def inputs(s,d,part):
    p=panel(s,d,part)
    q=read(f'weights-{s}')[d]
    pop,cos,hi,lo,bh,bl=[load(p,k) for k in ('pop','cos','hi','lo','hibias','lobias')]
    score=lambda key:q[key][0]*pop+q[key][1]*cos
    return score('old'),score('base'),cos,hi,lo,bh,bl
def rates(score):
    return metric(score).mean(0)
def diagnostics(s,d):
    old,base,cos,hi,lo,bh,bl=inputs(s,d,'valid')
    h=hi+lo
    curves={}
    for name,offset,y in [('old',old,h),('new',base,h),('personal',base,h-bh-bl),('hi',base,hi),('lo',base,lo),('bias',base,bh+bl)]:
        curves[name]=rnd([rates(offset+c*y) for c in grid])
    top=np.argpartition(-base[:,1:],9,axis=1)[:,:10]+1
    near=(base>base[:,:1]).sum(1)<50
    def rank(y):
        rivals=np.take_along_axis(y,top,axis=1)
        return float(((y[near,:1]>rivals[near])+.5*(y[near,:1]==rivals[near])).mean())
    with open(dataset(s,d)/'prep_data'/'HL_HF_graph_data.pkl','rb') as f:
        _,_,walk,_=pickle.load(f)
    w=folder(s)/'D-original-42'/'weights'/'domain_BMM'/'FedHCDR_seed42'/f'client{domains.index(d)}.pt'
    model=torch.load(w,map_location='cpu',weights_only=True)['model']
    walk=walk.cpu()
    init=torch.nn.functional.linear(walk,model['lo_model.user_emb_rw.weight'],model['lo_model.user_emb_rw.bias'])
    def energy(y):return float((y-y.mean(0)).square().sum()/y.square().sum())
    return dict(curves=curves,win=rnd([rank(y) for y in [h,hi,lo,bh+bl,h-bh-bl]]),
        user_variance=dict(walk=energy(walk),projected=energy(init)),
        D=rnd(rates(cos+h)),commercial=rnd(rates(bl)),nn=rnd(rates(h)))
if __name__=='__main__':
    for s in splits:
        a={d:diagnostics(s,d) for d in domains}
        avg={k:np.mean([np.array(v['curves'][k]) for v in a.values()],0) for k in a[domains[0]]['curves']}
        save(f'curves-{s}',dict(grid=grid,domains=a,avg={k:rnd(v) for k,v in avg.items()}))
        for k,v in avg.items():print(s,k,v[:,0].round(4),flush=True)
        print('share',a['Book']['user_variance'],'win',np.mean([v['win'] for v in a.values()],0),flush=True)
