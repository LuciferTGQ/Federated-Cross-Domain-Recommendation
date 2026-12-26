"""Count distinct returning accounts before and after the existing domain sample cap."""
from pathlib import Path
from collections import Counter
from datetime import date
import csv,json
import numpy as np
from cover_catalog import folder,select
dest=Path('private/evidence')
def counts():
    users,chosen=select()
    for d,chosen_d in chosen.items():
        p=folder/d
        trained={users[int(row.split()[0])] for row in (p/'train_data.txt').read_bytes().splitlines()}
        cuts=[(date(y,m,k)-date(1970,1,1)).days for y in (2016,2017,2018) for m,k in [(4,1),(6,30)]]
        cats={(y):set((Path('private/renew/frames')/str(y)/d/'catalog').read_bytes().splitlines()) for y in (2017,2018)}
        N=Counter()
        with (p/'eligible.tsv').open('rb') as f:
            for line in f:
                u,seq=line.rstrip().split(b'\t')
                days=set();seen=set()
                if b':17' not in seq and b':16' not in seq:continue
                for v in seq.split():
                    if v[-5:-3] not in (b'16',b'17'):continue
                    k=int(v[-5:])
                    if k<cuts[0]:continue
                    y=2018 if k>=cuts[4] else 2017 if k>=cuts[2] else 2016
                    base=2*(y-2016)
                    off=k-cuts[base]
                    if 0<=off<180:
                        q=base+off//90;days.add(q)
                        if y in cats and v[:-6] in cats[y]:seen.add(q)
                for q in days:
                    N[q,'all']+=1;N[q,'cap']+=int(u in chosen_d);N[q,'train']+=int(u in trained)
                    if q in seen:N[q,'any']+=1;N[q,'in_train']+=int(u in trained)
        for q,c in enumerate(cuts):
            yield [d,2016+q//2,q%2+2,*[('' if q<2 and k in ('any','in_train') else N[q,k]) for k in ('all','cap','train','any','in_train')]]
if __name__=='__main__':
    with (dest/'cohort.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('domain year block eligible_active selected_active train_active any_known_2017_on train_any_known_2017_on'.split())
        for row in counts():w.writerow(row);print(*row,flush=True)
