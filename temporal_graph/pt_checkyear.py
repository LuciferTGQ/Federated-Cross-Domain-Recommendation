"""Inference only: evaluate the saved recurrent weights on post-2015 / post-2017 events."""
import pt_train as pt
from pt_train import *
def current_data(b):
    folder=store/b.tag/(b.domain+'5')
    q=np.load(folder/'q.npz')
    b.s['later']=(gpu(q['x']).long(),None,gpu(q['c']).long())
    b.indices['later']=gpu(q['ids']).long()
    return SimpleNamespace(x=b.s['later'][0],c=b.s['later'][2],user=b.indices['later'],idx=5,path=folder)
def later_prior(b,part,sl):
    assert part=='later'
    return gpu(np.array(np.load(store/b.tag/(b.domain+'5')/'time.npy',mmap_mode='r')[sl]))
def late(tag):
    pt.full_prior=later_prior
    big=tag=='expanded';bs,_=ready(big)
    for seed in [42,2026,2027]:
        dest=dst/f'{tag}_late{seed}.json'
        root=store/tag/str(seed)
        _,ms,_=load(bs,big,'recent_silent',seed)
        coeff=json.loads((pub/f'{tag}_recent_silent_{seed}_rolling.json').read_text())['coeff']
        arms=json.loads((dst/f'{tag}_train{seed}.json').read_text())['arms']
        outputs={};save={}
        for b,m in zip(bs,ms):
            m.requires_grad_(False);d=b.domain
            q=current_data(b)
            center=train_center(m,b)
            embedding(q,m,m.encode(b.frames[3]))
            q.data={k:evidence(b,q,k) for k in ['real','swap']}
            nets={}
            for name in arms:
                net=Joint(m,name).cuda()
                net.load_state_dict(torch.load(root/(d+'_'+name+'.pt'),map_location='cpu',weights_only=True))
                nets[name]=net.eval()
            rec,outputs[d]=evaluate_all(m,b,q,center,coeff[d]['local'],nets,'later')
            save.update({d+'/'+k:v for k,v in rec.items()})
            del nets,q,center
        result=dict(test=outputs,macro={k:np.mean([v[k] for v in outputs.values()],axis=0).tolist() for k in outputs[d]})
        np.savez(root/'late.npz',**save)
        dest.write_text(json.dumps(result,indent=1))
        print(tag,seed,'later',{k:round(v[1][0],5) for k,v in result['macro'].items()},flush=True)
        del ms;gc.collect()
if __name__=='__main__':
    for tag in sys.argv[1:]:late(tag)
