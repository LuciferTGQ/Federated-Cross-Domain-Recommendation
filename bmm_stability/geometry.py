"""Variance alone does not measure which users or interests can be distinguished."""
from neural import *
def rank(z):
    z=z.double()
    z=z-z.mean(0)
    gram=z.T@z
    return float(gram.trace().square()/gram.square().sum())
@torch.no_grad()
def geometry(s,d):
    x=train_matrix(dataset(s,d))
    with open(dataset(s,d)/'prep_data'/'HL_HF_graph_data.pkl','rb') as f:
        uu,vv,m,_=pickle.load(f)
    out={'returns':rank(m),'svd32':rank(tensor(whiten(view(x,17))))}
    model=HL_HF(*x.shape,SimpleNamespace(cuda=True,gpu='0',n_rw=128)).cuda()
    model.eval()
    for name,root in [('D',folder(s)),('W',fixdir(s))]:
        w=root/'D-original-42'/'weights'/'domain_BMM'/'FedHCDR_seed42'/f'client{domains.index(d)}.pt'
        model.load_state_dict(torch.load(w,map_location='cpu',weights_only=True)['model'])
        model.graph_convolution_lo(uu.cuda(),vv.cuda(),(m if name=='D' else adjusted(m)).cuda())
        model.graph_convolution_hi(uu.cuda(),vv.cuda())
        out[name]=dict(lo=rank(normalize(model.lo_model.U_s)),hi=rank(normalize(model.hi_model.U_e)))
    return out
if __name__=='__main__':
    data={}
    for s in splits:
        while not (fixdir(s)/'D-original-42'/'run.json').exists():time.sleep(10)
        data[s]={d:geometry(s,d) for d in domains}
        save('geometry',data)
        print(s,data[s],flush=True)
