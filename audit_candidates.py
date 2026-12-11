"""Inspect already generated candidates without calling any model."""
import csv,hashlib,pickle
from pathlib import Path
from collections import defaultdict
from audit import read
import numpy as np
rows=[]
for domain in sorted(Path("work/data").glob("*_*")):
    for mode in ("valid","test"):
        other=defaultdict(set)
        for split in {"train","valid","test"}-{mode}:
            for u,v in read(domain/f"{split}_data.txt"):
                other[u].add(v)
        for path in sorted((domain/"prep_data").glob(f"*_{mode}_data.pkl")):
            with path.open("rb") as f:
                digest=hashlib.file_digest(f,"sha256").hexdigest()
                f.seek(0)
                records=pickle.load(f)
            users=read(domain/f"{mode}_data.txt")
            assert len(records)==len(users)
            slots=dup_slots=other_pos=true_pos=affected=0
            for (u,v),(pos,neg) in zip(users,records):
                assert v==pos
                assert len(neg)==999
                items=np.unique(neg)
                hits=int(np.isin(neg, list(other[u])).sum())
                other_pos+=hits
                affected+=hits>0
                slots+=len(neg)
                true_pos+=np.count_nonzero(neg==pos)
                dup_slots+=len(neg)-len(items)
            rows.append([domain.name,mode,path.name,len(records),slots,dup_slots,other_pos,affected,true_pos,digest])
with open("candidate_audit.csv","w",newline="",encoding="utf-8-sig") as f:
    w=csv.writer(f)
    w.writerow("domain split cache rows negative_slots repeated_slots other_positive_slots affected_rows target_as_negative sha256".split())
    w.writerows(rows)

