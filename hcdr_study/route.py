"""Disentangle transfer magnitude and donor weights; hold target acceptance fixed across controls."""
from measure import *
params=json.loads(Path('hcdr_study/estimates.json').read_text())
choice=json.loads(Path('hcdr_study/calibration.json').read_text())
def predict(scene,d,seed,p,src,e,null,raw,ref,add):
    meta=params[scene][d]
    assert src==meta['sources']
    pop,cos,net=(get(p,k) for k in ['pop','cos',f'net-{seed}'])
    u,v=meta['local']
    value=u*pop+v*cos
    r=value+choice[scene][str(seed)]['c']*net
    h=get(study/scene,'uni-'+d).astype('float32')[:,None]
    b=get(study/scene,'beta-'+d).astype('float32')[:,None]
    sh=np.random.default_rng(seed+347).permutation(len(h))
    eq=e.mean(-1)*meta['scale']
    dom=e@np.array(meta['coeff'],np.float32)
    add('u_personal',r+eq*h)
    add('u_shuffle',r+eq*h[sh])
    add('u_nonet',value+eq*h)
    add('u_cos',cos+eq*h)
    add('u_pop',pop+eq*h)
    add('u_wrong',r+null*meta['scale']*h)
    add('u_const',r+eq*h.mean())
    add('d_const',r+dom*b.mean())
    add('d_nonet',value+dom*b)
    add('u_fixed_gate_domain',r+dom*h)
    add('u_no_scale',r+e.mean(-1)*h)
    add('d_no_neural_global',value+dom)
def gate(scene,split):
    root=study/scene
    path=root/('pred-'+split)
    masks=Path('hcdr_study')/(scene+'-switch.json')
    if split=='valid':
        val=root/'pred-valid'
        base=max(['cos','D'],key=lambda k:get(val,k)[:,:,:,0].mean())
        delta=get(val,'u_personal')[:,:,:,0]-get(val,base)[:,:,:,0]
        se=delta.std(2,ddof=1)/np.sqrt(delta.shape[2])
        accepted=delta.mean(2)>se
        masks.write_text(json.dumps(dict(base=base,delta=rnd(delta.mean(2)),se=rnd(se),accept=accepted.tolist()),indent=1))
    rule=json.loads(masks.read_text())
    accepted=np.asarray(rule['accept'])
    print(scene,split,rule['base'],accepted.astype(int).tolist())
    z=get(path,rule['base'])
    out={}
    for k in ['u_personal','u_const','u_shuffle','u_wrong','u_nonet','cal_equal','cal_domain','cal_personal','cal','d_nonet']:
        m=np.where(accepted[:,:,None,None],get(path,k),z)
        np.save(path/('gate_'+k+'.npy'),m)
        out['gate_'+k]=info(m)
    return out
if __name__=='__main__':
    run(sys.argv[1:],'alternate',predict)
    for split in sys.argv[1:]:
        results={s:gate(s,split) for s in scenes if split!='clean' or s=='FKCB'}
        Path(f'hcdr_study/gate-{split}.json').write_text(json.dumps(results,indent=1))
