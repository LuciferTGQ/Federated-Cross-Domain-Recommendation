import csv, json, hashlib
from pathlib import Path
from collections import Counter

def read(path):
    return [tuple(map(int,line.split("\t"))) for line in path.read_text().splitlines()]

def audit():
    for domain,name,_,size,digest in json.loads(Path("data_manifest.json").read_text()):
        data=(Path("work/data")/domain/name).read_bytes()
        assert len(data)==size and hashlib.sha256(data).hexdigest()==digest
    rows=[]
    for d in sorted(Path("work/data").glob("*_*")):
        n,m=[int((d/f"num_{x}.txt").read_text()) for x in ("users","items")]
        splits=[read(d/f"{x}_data.txt") for x in ("train","valid","test")]
        a,b,c=map(set,splits)
        counts=[Counter(u for u,i in pairs) for pairs in splits]
        row=dict(domain=d.name,users=n,items=m,train=len(splits[0]),valid=len(splits[1]),test=len(splits[2]),
            duplicates=sum(len(p)-len(set(p)) for p in splits),train_valid=len(a&b),train_test=len(a&c),valid_test=len(b&c),
            invalid_ids=sum(not(0<=u<n and 0<=i<m) for pairs in splits for u,i in pairs),
            missing_train_users=n-len(counts[0]),invalid_holdouts=sum(counts[j][u]!=1 for j in (1,2) for u in range(n)))
        rows.append(row)
        if d.name.endswith("FKCB"):
            # First 16 aligned IDs, retain all their split assignments and compact items consistently.
            subset=[[p for p in pairs if p[0]<16] for pairs in splits]
            items={v:i for i,v in enumerate(sorted({v for pairs in subset for _,v in pairs}))}
            dest=Path("smoke/data")/d.name
            dest.mkdir(parents=True,exist_ok=True)
            for mode,pairs in zip(("train","valid","test"),subset):
                (dest/f"{mode}_data.txt").write_text("".join(f"{u}\t{items[v]}\n" for u,v in pairs))
            (dest/"num_users.txt").write_text("16")
            (dest/"num_items.txt").write_text(str(len(items)))
    with open("data_audit.csv","w",newline="",encoding="utf-8-sig") as file:
        writer=csv.DictWriter(file,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
if __name__=="__main__":
    audit()

