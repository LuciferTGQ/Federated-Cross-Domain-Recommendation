"""Secondary diagnostic: replace collapsed user vector by a prototype of their target training items.
Use centered item embeddings from the same two branches, train-free graph control included.
"""
from neural import *
@torch.no_grad()
def make_hist(s,d):
    x=train_matrix(dataset(s,d))
    a=tensor(x.toarray())
    with open(dataset(s,d)/'prep_data'/'HL_HF_graph_data.pkl','rb') as f:
        uu,vv,walk,_=pickle.load(f)
    uu,vv,walk=uu.cuda(),vv.cuda(),walk.cuda()
    torch.manual_seed(42)
    model=HL_HF(*x.shape,SimpleNamespace(cuda=True,gpu='0',n_rw=128)).cuda()
    model.eval()
    result={}
    for name in ['init','D','W']:
        if name!='init':
            root=fixdir(s) if name=='W' else folder(s)
            w=root/'D-original-42'/'weights'/'domain_BMM'/'FedHCDR_seed42'/f'client{domains.index(d)}.pt'
            model.load_state_dict(torch.load(w,map_location='cpu',weights_only=True)['model'])
        model.graph_convolution_lo(uu,vv,adjusted(walk) if name=='W' else walk)
        model.graph_convolution_hi(uu,vv)
        def score(v):
            b=normalize(v-v.mean(0))
            return normalize(a@b)@b.T
        h=score(model.hi_model.V_e)+score(model.lo_model.V_s)
        for part in ['valid','test']:
            p=dataset(s,d)
            c=tensor(np.column_stack([np.loadtxt(p/(part+'_data.txt'),dtype=np.int64)[:,1],np.load(p/(part+'_neg.npy'))]))
            np.save(panel(s,d,part)/('hist-'+name),h.gather(1,c).cpu().numpy())
def evaluate_hist(s,part,policy=None):
    a={}
    for d in domains:
        base=inputs(s,d,part)[1]
        for name in ['init','D','W']:
            h=load(panel(s,d,part),'hist-'+name)
            if policy is None:
                a.setdefault(name,[]).append([rates(base+c*h) for c in grid])
            else:
                a.setdefault(name,[]).append(metric(base+policy[name]*h))
    if policy is None:
        v={k:np.mean(y,axis=0) for k,y in a.items()}
        return dict(curves={k:rnd(z) for k,z in v.items()},choice={k:grid[np.argmax(z[:,0])] for k,z in v.items()})
    return {k:dict(avg=rnd(np.mean(y,(0,1))),domains=rnd(np.mean(y,1))) for k,y in a.items()}
if __name__=='__main__':
    for s in splits:
        p=fixdir(s)/'D-original-42'/'run.json'
        while not p.exists():time.sleep(10)
        if json.loads(p.read_text())['exit']:raise RuntimeError(s)
        if (out/f'history-valid-{s}.json').exists():continue
        for d in domains:make_hist(s,d)
        valid=evaluate_hist(s,'valid')
        save(f'history-valid-{s}',valid)
        print(s,valid['choice'],{k:round(max(row[0] for row in v),4) for k,v in valid['curves'].items()},flush=True)
    save('history-test',{s:evaluate_hist(s,'test',read(f'history-valid-{s}')['choice']) for s in splits})
