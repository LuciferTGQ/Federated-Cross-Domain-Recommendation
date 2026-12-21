from augmented import *
from identity import permutation
from tables import table,fmt,delta

@torch.no_grad()
def evaluate_aug(s):
    root=augdir(s)
    val=read(f'augmented-{s}')
    best={k:grid[np.argmax(np.array(v)[:,0])] for k,v in val['avg'].items()}
    a={}
    xs={g:train_matrix(dataset(s,g)) for g in domains}
    q=read(f'weights-{s}')
    rep={g:whiten(view(x,17)) for g,x in xs.items()}
    rotation=np.linalg.qr(np.random.default_rng(413).standard_normal((128,96)))[0].T
    for d,x in xs.items():
        with open(dataset(s,d)/'prep_data'/'HL_HF_graph_data.pkl','rb') as f:
            uu,vv,walk,_=pickle.load(f)
        w=root/'D-original-42'/'weights'/'domain_BMM'/'FedHCDR_seed42'/f'client{domains.index(d)}.pt'
        model=HL_HF(*x.shape,SimpleNamespace(cuda=True,gpu='0',n_rw=128)).cuda()
        model.load_state_dict(torch.load(w,map_location='cpu',weights_only=True)['model'])
        model.eval()
        model.graph_convolution_hi(uu.cuda(),vv.cuda())
        hi=normalize(model.hi_model.U_e)@normalize(model.hi_model.V_e).T
        p=dataset(s,d)
        c=tensor(np.column_stack([np.loadtxt(p/'test_data.txt',dtype=np.int64)[:,1],np.load(p/'test_neg.npy')]))
        _,base,cos,dh,dl,*_=inputs(s,d,'test')
        def add(k,y):a.setdefault(k,[]).append(metric(y))
        def score(feat):
            z=(adjusted(walk)+torch.from_numpy(feat))*(.5**.5)
            model.graph_convolution_lo(uu.cuda(),vv.cuda(),z.cuda())
            lo=normalize(model.lo_model.U_s)@normalize(model.lo_model.V_s).T
            return lo.gather(1,c).cpu().numpy()
        lo=score(np.load(root/'src'/'aligned.npy'))
        h=hi.gather(1,c).cpu().numpy()
        add('D-raw',cos+dh+dl)
        add('A-raw',cos+h+lo)
        add('base',base)
        add('A-val',base+best['both']*(lo+h))
        add('A-low',base+best['lo']*lo)
        add('A-one',base+lo+h)
        for v in views:
            z=np.hstack([rep[g] if g==d else rep[g][permutation(xs[g],510+v)] for g in domains])@rotation
            neg=score((z/np.sqrt(np.mean(z**2))).astype('float32'))
            add('A-wrong',cos+h+neg)
            add('A-val-wrong',base+best['both']*(h+neg))
            for name in ['mean','shrink']:
                e=load(panel(s,d,'test'),f'{name}-{v}')@np.array(q[d]['profiles'][str(v)][name],np.float32)
                add(name,base+e)
                add(name+'-A',base+e+best['both']*(lo+h))
    return {k:np.stack(y).reshape(3,-1,len(y[0]),3).mean(1) for k,y in a.items()}
