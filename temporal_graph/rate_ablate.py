"""Distinguish age preferences from ordered prefixes and identity-specific messages."""
from rate_transfer import *
def view_ext(d,j,kind='extra'):
    u,x=view(d,j)
    p=folder(d,j)
    extra=np.load(p/('context.npz' if d in names else 'rhythm.npz'))[kind]
    return torch.cat([u,tensor(extra)],1),x
def study(tag,domains):
    prior=np.load(bank/(tag+'_rate.npz'))
    more={};log={}
    for d in domains:
        models={}
        units=[]
        for j in [1,2]:
            _,x,c,g=block(d,j)
            units.append((view_ext(d,j)[0],x,c,g))
        models['activity']=estimate(units,7)
        models['bag']=estimate(units,17)
        models['cross']=estimate(units,33)
        models['crossCut']=models['cross'][:27]
        models['crossWrong']=models['cross']
        log[d]={}
        _,x,c,g=block(d,3)
        for k,w in models.items():
            u=view_ext(d,3,'shuffled' if k=='crossWrong' else 'extra')[0]
            log[d][k]=predict(w,(u,x,c,g)).tolist()
            more[d+'_'+k]=w
    out={k:np.mean([log[d][k] for d in domains],0).tolist() for k in next(iter(log.values()))}
    for k,v in out.items():print(tag,k,np.round(v,4),flush=True)
    (export/(tag+'_rate_ablate_valid.json')).write_text(json.dumps(dict(domains=log,macro=out),indent=1))
    np.savez(bank/(tag+'_all_rates.npz'),**more,**dict(prior))
if __name__=='__main__':
    torch.set_num_threads(2)
    for tag,domains in [('douban',dom),('expanded',names)]:study(tag,domains)
