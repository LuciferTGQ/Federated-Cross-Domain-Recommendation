"""Model item-level forward evidence as an interaction, not an automatic bonus."""
from route_fit import *
def learn(d):
    w=np.asarray(json.loads((out/'weights.json').read_text())[d]['direction'],'f')
    z=features(d,'train').astype('f')
    x,u,o=raw(d,'train')
    e=x[:,:,3:5]
    support=np.tanh(z[:,:,3:4]+z[:,:,5:6])
    result={}
    for name,v in [('profile',e),('gate',np.concatenate((e,e*support),2))]:
        result[name]=residual(v[o],z[o]@w).tolist()
    print(d,result,flush=True)
    return result
def valid(d,params):
    tag='silent' if corp=='douban' else 'localStream'
    parent=out if corp=='douban' else base
    cfg=json.loads((out/'readout.json').read_text())
    h=features(d,'valid')
    x,u,o=raw(d,'valid')
    e=x[:,:,3:5]
    support=np.tanh(h[:,:,3:4].astype('f')+h[:,:,5:6].astype('f'))
    a=np.load(out/f'{d}_valid_direction.npy')
    effects={'local':0,'profile':e@np.array(params['profile'],'f'),'gate':np.concatenate((e,e*support),2)@np.array(params['gate'],'f')}
    r={}
    for s in seeds:
        pred=np.load(parent/(tag+str(s))/'valid.npz')[d]
        alpha=cfg[tag+str(s)]['direction']['alpha']
        for k,v in effects.items():
            r.setdefault(k,[]).append(metrics(rank(pred+alpha*(a+v))).tolist())
    print(d,{k:round(float(np.mean(v,0)[0]),4) for k,v in r.items()},flush=True)
    return r
if __name__=='__main__':
    params={d:learn(d) for d in dom}
    (export/(corp+'_pathgate.json')).write_text(json.dumps(params,indent=1))
    (export/(corp+'_valid.json')).write_text(json.dumps({d:valid(d,params[d]) for d in dom},indent=1))
