"""Matched reproduction of the earlier direction readout, frozen pre-2014 graph only."""
from pair_eval import *
from pair_fixed import fixed
@torch.no_grad()
def run(modes):
    sets,_=setup()
    valid=[tensor(np.load(out/f'transfer/{d}_valid_direction.npy')) for d in dom]
    test=[tensor(fixed(d)) for d in dom]
    grid=[0.,.25,.5,1.,2.,4.]
    path=dest/'direction.json'
    report=json.loads(path.read_text()) if path.exists() else {}
    for seed in seeds:
        for mode in modes:
            t=folder/f'eval_{mode}_{seed}'
            if (t/'direction.npz').exists() and mode+str(seed) in report:continue
            src=lookup(mode,seed)
            states=torch.load(src/'best.pt',map_location='cpu',weights_only=True)
            v=[];z=[]
            for i,(b,d) in enumerate(zip(sets,dom)):
                m=PairSeq(b,mode.split('_')[0]).cuda().eval()
                m.load_state_dict(states[i]);m.drop_pair=mode in ['stream','noComm']
                y=score(m,b,d,'valid').gather(1,b.s['valid'][2])
                v.append([stats((y+a*valid[i]).cpu().numpy())[0] for a in grid])
                z.append(score(m,b,d,'test'))
            curve=np.mean(v,0);alpha=grid[curve.argmax()]
            ref=report['stream'+str(seed)]['alpha'] if mode!='stream' else alpha
            destfile=t/'direction.npz'
            obs={}
            for d,b,x,bias in zip(dom,sets,z,test):
                inputs,_,cand=b.s['test']
                for k,a in [('direction',alpha),('common',ref)]:
                    obs[d+'_'+k]=ranks(x+a*bias,inputs,cand)
            np.savez(destfile,**obs)
            report[mode+str(seed)]=dict(grid=grid,alpha=alpha,curve=curve.tolist(),ref=ref)
            print(mode,seed,alpha,ref,np.round(np.mean([metrics(obs[d+'_direction']).mean(1) for d in dom],0)[:,0],4),flush=True)
    (dest/'direction.json').write_text(json.dumps(report,indent=1))
if __name__=='__main__':run(sys.argv[1:])
