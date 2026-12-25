"""Account-paired estimates using shared predictions, saved aggregates only."""
import numpy as np,json,csv,sys
from pathlib import Path
from relation_report import estimate
from sparse_summary import metrics
src=Path('private/personal')
dst=Path('temporal_graph/personal')
seeds=[42,2026,2027]
def compare(tag,name):
    domains=list(json.loads((dst/(tag+'_later.json')).read_text()))
    with np.load(src/tag/'42'/(name+'.npz')) as a:
        keys=[key.split('/')[-1] for key in a if key.startswith(domains[0]+'/') and a[key].ndim==2 and a[key].shape[0]==2 and np.issubdtype(a[key].dtype,np.integer)]
        ids=[a[d+'/id'] for d in domains];overlap=[a[d+'/overlap'] for d in domains]
    values={};rows=[];report={}
    for s in seeds:
        with np.load(src/tag/str(s)/(name+'.npz')) as z:
            for i,d in enumerate(domains):assert np.array_equal(z[d+'/id'],ids[i])
            for k in keys:
                vals=[z[d+'/'+k] for d in domains]
                values.setdefault(k,[]).append(vals)
                rec=[metrics(r).mean(1) for r in vals]
                for label,v in zip(domains+['macro'],rec+[np.mean(rec,0)]):
                    rows.append([tag,name,label,k,s,*list(v.ravel())])
    means={}
    for k,v in values.items():
        means[k]=[np.mean([100/vals[i] for vals in v],0) for i in range(3)]
        by_domain=np.array([a.mean(1) for a in means[k]])
        by_seed=np.array([np.mean([metrics(r).mean(1) for r in vals],0) for vals in v])
        report[k]=dict(macro=by_seed.mean(0).tolist(),full_by_seed=by_seed[:,1,0].tolist(),full_by_domain=by_domain[:,1].tolist())
    if name in ('results','late'):
        compare=[('control','base'),('scalar','control'),('joint','control'),('joint','scalar'),('joint','scramble'),('joint','joint_cut'),('joint','joint_swap'),('joint','joint_votes'),('state','control')]
    elif name.startswith('fed'):
        compare=[('local','base'),('fed','base'),('fed','local'),('flat','fed'),('both','fed'),('both','base'),('both','local'),('both','flat'),('both','profile'),('both','permuted'),('both','both_cut'),('both','both_swap'),('both','both_novote'),('both','both_reverse'),('both','no_network'),('profile','fed')]
    elif name.startswith('counter'):
        compare=[('joint','base'),('joint','mean_gate'),('joint','reverse'),('joint','no_attention'),('scalar','base'),('scalar','wrong')]
    elif name.startswith(('anch','short')):
        compare=[('joint','base'),('joint','scalar'),('joint','scramble'),('joint','joint_swap'),('joint','joint_hidden'),('joint','joint_votes'),('state','base'),('scalar','base')]
    elif name.startswith('risk'):
        compare=[(k,'base') for k in keys if k!='base']+[(a,b) for a,b in [
            ('rich_personal','thin_personal'),('rich_scalar','thin_scalar'),('rich_stable','thin_stable'),
            ('rich_personal','rich_scalar'),('thin_personal','thin_scalar'),('rich_stable','rich_personal'),
            ('rich_personal','wrong_personal'),('rich_scalar','wrong_scalar'),('rich_stable','wrong_stable')]]
    else:compare=[(k,'base') for k in keys if k!='base']+[('real','wrong')]
    dif={a+'-'+b:(means[a],means[b]) for a,b in compare}
    if name.startswith('anch') and all((src/tag/str(s)/('short'+name[-1]+'.npz')).exists() for s in seeds):
        others=[]
        for s in seeds:
            with np.load(src/tag/str(s)/('short'+name[-1]+'.npz')) as zz:
                assert all(np.array_equal(zz[d+'/id'],ids[i]) for i,d in enumerate(domains))
                others.append([100/zz[d+'/joint'] for d in domains])
        dif['joint-short']=(means['joint'],[np.mean([v[i] for v in others],axis=0) for i in range(3)])
    total=estimate(dif,ids,[np.ones(len(u),bool) for u in ids]);aligned=estimate(dif,ids,overlap)
    return rows,dict(queries={d:[len(u),int(m.sum())] for d,u,m in zip(domains,ids,overlap)},scores=report,diff=total,aligned=aligned)
if __name__=='__main__':
    for tag in sys.argv[1:]:
        rows=[];res={}
        for name in ['results','late','fed4','fed5','risk4','risk5','annual5','anch4','anch5','short4','short5','counter4','counter5']:
            if not all((src/tag/str(s)/(name+'.npz')).exists() for s in seeds):continue
            r,v=compare(tag,name);rows+=r;res[name]=v
            print(tag,name,{k:round(z['macro'][1][0],5) for k,z in v['scores'].items()},flush=True)
        with (dst/(tag+'_metrics.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['corpus','period_model','domain','arm','seed','sampleMRR','sampleHR10','sampleNDCG10','fullMRR','fullHR10','fullNDCG10']);w.writerows(rows)
        (dst/(tag+'_paired.json')).write_text(json.dumps(res,indent=1))
