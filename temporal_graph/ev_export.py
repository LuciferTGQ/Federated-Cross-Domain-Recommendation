"""Copy only allow-listed aggregate CSVs and the protocol snapshots."""
import csv,hashlib,json,shutil
from pathlib import Path
from collections import Counter
import numpy as np
src=Path('private/evidence')
out=Path('temporal_graph/evidence')
def read(path):
    with (src/path).open() as f:return list(csv.DictReader(f))
def write(name,cols,rows):
    with (out/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(cols.split());w.writerows(rows)
def export():
    out.mkdir(exist_ok=True)
    for key in ['results','pairs','moves','seeds','joint_group','joint_pairs','joint_leverage']:
        shutil.copyfile(src/'report_choice'/f'{key}.csv',out/f'{key}.csv')
    for key in ['time_audit.csv','rank_components.csv','design.json','online_design.json','history.csv',
             'state_results.csv','state_pairs.csv','extra_short_results.csv','extra_short_pairs.csv']:
        shutil.copyfile(src/key,out/key)
    for stage in ('short','old'):
        for key in ('coverage','results','pairs'):
            shutil.copyfile(src/'online'/f'{stage}_{key}.csv',out/f'online_{stage}_{key}.csv')
    for key in ['overview','domain','differences','curve','probe']:
        shutil.copyfile(src/'static'/'42'/f'{key}.csv',out/f'fkcb_{key}.csv')
    tables=[]
    for tag in ['amazon','douban']:
        for period in ['revisit','short']:
            for r in json.loads((src/f'{tag}_{period}.json').read_text()):
                tables.append([tag,period,r.get('domain',r.get('d')),r.get('period',r.get('j')),r['date'],
                    r.get('end_exclusive',r.get('end')),r.get('observed_days',45 if period=='revisit' else 21),
                    r['eligible'],r['queries'],r['covered']])
    write('windows.csv','dataset horizon domain period date end_exclusive observed_days eligible queries covered',tables)
    metrics=read('report_choice/results.csv')+read('extra_short_results.csv')
    pairs=read('report_choice/pairs.csv')+read('extra_short_pairs.csv')
    summary=[]
    for t in ['a17','a18','return','d16','d17','ar17','dr16','dr17','fast17','fast18','fastd16','fastd17']:
        panel={r['arm']:r for r in metrics if r['test']==t and r.get('scope','pool')=='pool' and r.get('group','all')=='all'}
        for arm,ref in [('local_knn','local'),('plus','twin')]:
            for met in ['MRR','HR10','NDCG10']:
                r=next(r for r in pairs if (r['test'],r['group'],r['arm'],r['reference'],r['metric'])==(t,'all',arm,ref,met))
                summary.append([t,r['n'],met,arm,ref,panel[arm][met],panel[ref][met],*[r[c] for c in ['delta','low','high','seed42','seed2026','seed2027']]])
    write('contrasts.csv','test n metric arm reference score baseline delta low high seed42 seed2026 seed2027',summary)
    coeff=[]
    for name in ['models','gain_models','order_models','choice_models','mirror_models','state_models']:
        for f in sorted((src/name).glob('*/*.json')):
            data=json.loads(f.read_text())
            for k,v in data.items():
                if isinstance(v,dict) and 'coef' in v:
                    coeff.append([name,f.parent.name,f.stem,k,data.get('through'),data.get('seconds'),data.get('peakMB'),v['status'],len(v['coef'])])
    write('fitted.csv','family training_window seed arm through family_seconds family_peak_MB status parameter_count',coeff)
    print('aggregated',len(summary),'contrasts and',len(coeff),'fits')
if __name__=='__main__':export()
