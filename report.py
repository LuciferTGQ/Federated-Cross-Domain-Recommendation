"""Build paper and measured result tables from local sources."""
import csv,json,re
from pathlib import Path
def save(name,rows):
    if rows:
        with open(name,"w",newline="",encoding="utf-8-sig") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

def main():
    paper=Path("paper.txt").read_text(encoding="utf8")
    scenarios={"FKCB":"Food Kitchen Clothing Beauty","SCEC":"Sports Clothing Elec Cell","SGHT":"Sports Garden Home Toys"}
    reference={}
    rows=[]
    for table,(sc,domains) in enumerate(scenarios.items(),2):
        block=paper.split(f"Table {table}: Federated experimental results",1)[1].split("FedHCDR(Ours)",1)
        lines=(block[0]+"FedHCDR(Ours)"+block[1].splitlines()[0]).splitlines()
        for line in lines:
            parts=line.split()
            if len(parts)!=16 or not all(re.fullmatch(r"\d+\.\d+",v) for v in parts[1:]):
                continue
            for i,d in enumerate(domains.split()+["Avg"]):
                model=parts[0].replace("(Ours)","")
                values=list(map(float,parts[1+i*3:4+i*3]))
                reference[sc,model,d]=values
                rows.append(dict(scenario=sc,model=model,domain=d,MRR_pct=values[0],HR10_pct=values[1],NDCG10_pct=values[2]))
    assert len(rows)==120
    save("paper_results.csv",rows)
    # The ablation table gives scenario averages only.
    ablation = paper.split("Table 5: Ablation study", 1)[1]
    variants = {"LocalHF": "LocalHF", "FedHF": "FedHCDR - w/o (HSD, HCL)", "FedHCDR-noHCL": "FedHCDR - w/o HCL"}
    for method, label in variants.items():
        values = re.search(r"^\s*" + re.escape(label) + r"[ \t]+([\d. \t]+)$", ablation, re.M).group(1).split()
        assert len(values) == 9
        for i, scenario in enumerate(scenarios):
            reference[scenario, method, "Avg"] = list(map(float, values[i*3:i*3+3]))
    measured=[]
    runs=[]
    for path in sorted(Path("runs").glob("*/run.json")):
        meta=json.loads(path.read_text(encoding="utf8"))
        args = meta["argv"]
        action = "eval" if "--do_eval" in args else "resume" if meta.get("source_run") else "train"
        run = dict(run=path.parent.name, mode=meta["mode"], scenario=meta["scenario"], method=meta["method"],
                   action=action, source_run=meta.get("source_run") or "", status=meta["status"],
                   seconds=meta.get("seconds",""), metadata=str(path), log=str(path.parent/"console.log"),
                   weights=args[args.index("--checkpoint_dir")+1])
        for name in ("seed", "num_round", "local_epoch", "batch_size", "frac", "lr", "lam", "gamma"):
            run[name] = args[args.index("--" + name) + 1]
        runs.append(run)
        if meta["status"]!="complete":
            continue
        log=next((path.parent/"log").rglob("*.log")).read_text()
        final=log.rsplit(" | Test:",1)[1]
        domains=scenarios[meta["scenario"]].split()
        av=[re.search(p,final)[1] for p in [r"MRR: ([\d.]+)",r"HR @1\|5\|10: [\d.]+\s+[\d.]+\s+([\d.]+)",r"NDCG @5\|10: [\d.]+\s+([\d.]+)"]]
        for d in ["Avg"]+domains:
            vals=av if d=="Avg" else re.search(d+r" MRR: ([\d.]+)\s+HR @10: ([\d.]+)\s+NDCG @10: ([\d.]+)",final).groups()
            vals=[round(float(x)*100,3) for x in vals]
            key=meta["scenario"],{"LocalMF":"NeuMF","FedGNN":"FedGNN"}.get(meta["method"],meta["method"]),d
            ref=reference.get(key,[""]*3) if meta["mode"]=="formal" else [""]*3
            row=dict(run=path.parent.name,mode=meta["mode"],action=action,source_run=run["source_run"],scenario=meta["scenario"],method=meta["method"],domain=d,seed=run["seed"])
            for i,k in enumerate(["MRR","HR10","NDCG10"]):
                row[k+"_pct"]=vals[i]
                row["paper_"+k+"_pct"]=ref[i]
                row["delta_"+k+"_pp"]=round(vals[i]-ref[i],3) if ref[i]!="" else ""
            measured.append(row)
    save("runs.csv",runs)
    save("results.csv",measured)
if __name__=="__main__":
    main()


