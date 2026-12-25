"""Stress-test stage weights and the cost of changing the incumbent top choice."""
from credit_model import *
from scipy.special import ndtr
guard=root/'guard'
def smooth(u):
    # Smooth counterpart of the positive-part rule; a neutral signal implies half strength.
    return ndtr(u.sum(0)/np.linalg.norm(u,axis=0).clip(min=1.e-8))
def run():
    guard.mkdir(exist_ok=True);report=[]
    for t in clients:
        for s in runs(t):
            for d in clients[t]:
                for j in (4,5):
                    p=get(t,d,s,j);past=get(t,d,s,j-1)
                    history=gains(past,True)
                    weights=smooth(history)
                    prior=smooth(gains(get(t,d,s,3),True))
                    original=strength(history)
                    with np.load(root/'null'/t/str(s)/(d+str(j-1)+'.npz')) as f:
                        noise=f['noise'];mask=f['mask']
                    prior_winner=local_top(p.z,p.col)[:,0]
                    row=np.arange(len(p.y))
                    predictions={}
                    def run_arm(name,a,b,base=p.A,protect=True):
                        admission=base@a;order=base@b
                        registered=np.quantile((noise@b).max(1),.90)
                        if protect:
                            order[row,prior_winner]+=registered if protect!='lock' else np.ptp(p.z+order,axis=1)+1
                        pred=deploy(p,admission,order)
                        predictions[name]=pred
                        report.append([t,j,d,s,name,*a,*b,len(mask),registered,
                            int(((pred==1)&(p.base!=1)).sum()),int(((pred!=1)&(p.base==1)).sum())])
                    one=np.ones(2)
                    run_arm('lock',one,one,protect='lock')
                    run_arm('guard_long',one,one)
                    run_arm('guard_hard',*original[:2])
                    run_arm('smooth',*weights[:2],protect=False)
                    run_arm('guard',*weights[:2])
                    run_arm('guard_swap',*weights[:2],base=p.B)
                    run_arm('guard_equal',*[np.full(2,u.mean()) for u in weights[:2]])
                    run_arm('guard_crossed',weights[0,::-1],weights[1,::-1])
                    run_arm('guard_shared',weights[2],weights[2])
                    run_arm('guard_order',one*0,weights[1])
                    run_arm('guard_admit',weights[0],one*0)
                    run_arm('smooth_lock',*weights[:2],protect='lock')
                    run_arm('guard_initial_weights',*prior[:2])
                    if j==5:
                        with np.load(root/'null'/t/str(s)/(d+'3.npz')) as f:
                            noise=f['noise'];mask=f['mask']
                    run_arm('guard_static',*prior[:2])
                    file=guard/f'{t}_{d}_{s}_{j}.npz'
                    if not file.exists():np.savez(file,**predictions)
    write(guard,'guard_all','data period target seed method a0 a1 b0 b1 n noise_q90 new1 lost1',report)
if __name__=='__main__':run()
