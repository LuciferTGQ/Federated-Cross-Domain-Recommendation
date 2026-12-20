"""Post-hoc diagnostics, never used as inference features or train labels."""
from measure import *
def compare(scene,split):
    root=study/scene
    pred=root/('pred-'+split)
    true=get(pred,'cal_domain')
    keys=['cal','D','cal_simple','cos','cal_no_net_source','cal_wrong_source','cal_personal']
    out={}
    for j,d in enumerate(scenes[scene]):
        panel=root/'panels'/split/d
        supported=get(panel,'cos')[:,0]>np.log(.03)+1e-5
        freq=np.rint(np.expm1(get(panel,'pop')[:,0]))
        folder=Path('private/hcdr-v2'+('-fkcb' if scene=='FKCB' else ''))/'src'/'data'/(d+'_'+scene)
        history=np.bincount(np.loadtxt(folder/'train_data.txt',dtype=int)[:,0])
        q1,q2=np.quantile(history,[1/3,2/3])
        out[d]={}
        for k,mask in dict(all=freq>=0,no_path=~supported,has_path=supported,zero=freq==0,rare=(freq>=1)&(freq<=5),
                            middle=(freq>5)&(freq<=20),head=freq>20,
                            low=history<=q1,mid=(history>q1)&(history<=q2),high=history>q2).items():
            if not mask.any():continue
            x=true[:,j,mask]
            stats=dict(n=int(mask.sum()),cal_domain=rnd(x.mean((0,1))))
            for method in keys:
                y=get(pred,method)[:,j,mask]
                z=x-y
                stats[method]=dict(delta=rnd(z.mean((0,1))),wins10=rnd((z[:,:,1]>0).sum(1)),losses10=rnd((z[:,:,1]<0).sum(1)))
            out[d][k]=stats
        print(split,d,'paths',round(supported.mean(),2),'MRR delta vs cal / D, count',[(k,round(g['cal']['delta'][0],2),round(g['D']['delta'][0],2),g['n']) for k,g in out[d].items() if k in ('all','no_path','has_path')])
    return out
if __name__=='__main__':
    data={scene:{s:compare(scene,s) for s in (['test','clean'] if scene=='FKCB' else ['test'])} for scene in scenes}
    Path('hcdr_study/groups.json').write_text(json.dumps(data,ensure_ascii=False,indent=1))
