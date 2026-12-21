from check_net import *
from repair import adjusted,fixdir
import time
def netfile(s,d,part,key):return panel(s,d,part)/('walk-'+key+'.npy')
def fraction(x):return float((x-x.mean(0)).square().sum()/x.square().sum())
@torch.no_grad()
def pack(s,d,intervention):
    x=train_matrix(dataset(s,d))
    root=fixdir(s) if intervention else folder(s)
    with open(dataset(s,d)/'prep_data'/'HL_HF_graph_data.pkl','rb') as f:
        uu,vv,walk,_=pickle.load(f)
    w=root/'D-original-42'/'weights'/'domain_BMM'/'FedHCDR_seed42'/f'client{domains.index(d)}.pt'
    model=HL_HF(*x.shape,SimpleNamespace(cuda=False,gpu='0',n_rw=128))
    model.load_state_dict(torch.load(w,map_location='cpu',weights_only=True)['model'])
    model.eval()
    walk=walk.cpu()
    if intervention:walk=adjusted(walk)
    layer=model.lo_model.user_emb_rw
    no_bias=walk@layer.weight.T
    init=layer(walk)
    model.graph_convolution_lo(uu.cpu(),vv.cpu(),walk)
    model.graph_convolution_hi(uu.cpu(),vv.cpu())
    user=normalize(model.lo_model.U_s)
    lo=user@normalize(model.lo_model.V_s).T
    hi=normalize(model.hi_model.U_e)@normalize(model.hi_model.V_e).T
    def frac(y):return float(y.mean(0).var()/y.var(dim=1).mean())
    if intervention:
        for part in ['valid','test']:
            r=dataset(s,d)
            pos=np.loadtxt(r/(part+'_data.txt'),dtype=np.int64)[:,1]
            c=torch.tensor(np.column_stack([pos,np.load(r/(part+'_neg.npy'))]))
            for name,y in [('hi',hi),('lo',lo)]:
                np.save(netfile(s,d,part,name),y.gather(1,c).numpy())
                np.save(netfile(s,d,part,name+'bias'),y.mean(0)[c].numpy())
    return dict(walk=fraction(walk),no_bias=fraction(no_bias),init=fraction(init),lo_direction=fraction(user),
        ratio_input_to_bias=float(no_bias.norm(dim=1).mean()/layer.bias.norm()),lo_common=frac(lo),sum_common=frac(lo+hi))
def methods(s,d,part):
    old,base,cos,hi,lo,bh,bl=inputs(s,d,part)
    p=panel(s,d,part)
    wi,wl,bi,blw=[load(p,'walk-'+k) for k in ('hi','lo','hibias','lobias')]
    return base,cos,dict(D=hi+lo,center=hi+lo-bh-bl,high=hi,W=wi+wl,Wcenter=wi+wl-bi-blw)
def train_info(s,root):
    p=root/'D-original-42'
    return dict(exp.stats(p),seconds=round(json.loads((p/'run.json').read_text())['seconds'],2))
def build(s):
    stats={d:{'D':pack(s,d,False),'W':pack(s,d,True)} for d in domains}
    record={'D':train_info(s,folder(s)),'W':train_info(s,fixdir(s))}
    curves={}
    for d in domains:
        base,cos,ys=methods(s,d,'valid')
        for k,v in ys.items():
            curves.setdefault(k,[]).append([rates(base+c*v) for c in grid])
    avg={k:np.mean(v,0) for k,v in curves.items()}
    chosen={k:grid[np.argmax(v[:,0])] for k,v in avg.items()}
    print(s,record,stats['Book'],chosen,flush=True)
    return dict(train=record,energy=stats,grid=grid,curves={k:rnd(v) for k,v in avg.items()},chosen=chosen)
def evaluate(s,chosen):
    result={}
    for d in domains:
        base,cos,ys=methods(s,d,'test')
        def add(k,y):result.setdefault(k,[]).append(metric(y))
        add('base',base)
        for k,v in ys.items():
            add(k+'-val',base+chosen[k]*v)
            add(k+'-one',base+v)
            if k in ['D','W']:add(k+'-raw',cos+v)
        for typ in ['shrink','mean']:
            for j in views:
                w=read(f'weights-{s}')[d]['profiles'][str(j)][typ]
                score=base+load(panel(s,d,'test'),f'{typ}-{j}')@np.array(w,np.float32)
                add(typ,score)
                for k in ['W','Wcenter','high']:add(typ+'-'+k,score+chosen[k]*ys[k])
    scores={}
    for k,y in result.items():
        a=np.stack(y).reshape(len(domains),-1,len(y[0]),3).mean(1)
        scores[k]=dict(avg=rnd(a.mean((0,1))),domains=rnd(a.mean(1)))
    print(s,{k:round(v['avg'][0],4) for k,v in scores.items() if not k.startswith(('mean','shrink'))},flush=True)
    return scores
if __name__=='__main__':
    for s in splits:
        p=fixdir(s)/'D-original-42'/'run.json'
        while not p.exists():
            time.sleep(10)
        if json.loads(p.read_text())['exit']:raise RuntimeError(s)
        if not (out/f'validation-{s}.json').exists():save(f'validation-{s}',build(s))
    save('neural-test',{s:evaluate(s,read(f'validation-{s}')['chosen']) for s in splits})
