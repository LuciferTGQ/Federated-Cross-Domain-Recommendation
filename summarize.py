"""Extract validation trajectories, paired changes and run provenance (no raw logs)."""
import argparse
import csv
import json
import re
from pathlib import Path

FIELDS = ("MRR", "HR10", "NDCG10")
DOMAINS = ("Avg", "Food", "Kitchen", "Clothing", "Beauty")


def validation(folder):
    text = next((folder / "log").rglob("*.log")).read_text(errors="replace")
    parts = re.split(r"Epoch(\d+) Valid:", text)
    curve = []
    for epoch, block in zip(parts[1::2], parts[2::2]):
        lines = [line.split(" | ", 1)[-1].strip() for line in block.strip().splitlines()]
        if len(lines) < 7:
            continue
        values = [float(line.split()[-1]) for line in lines[:3]]
        metrics = {"Avg": values}
        for line in lines[3:7]:
            metrics[line.split()[0]] = [float(v) for v in re.findall(r"0\.\d+", line)]
        allowed = (set(DOMAINS), {"Avg", "Sports", "Clothing", "Elec", "Cell"})
        assert set(metrics) in allowed and all(len(v) == 3 for v in metrics.values())
        curve.append(dict(epoch=int(epoch), improved="Validation score increased" in block,
                          metrics={d: [round(x * 100, 2) for x in vals] for d, vals in metrics.items()}))
    return curve


def trajectory(folder):
    m = json.loads((folder / "run.json").read_text())
    curve = validation(folder)
    if m.get("source") and curve:
        history = trajectory(folder.parent / m["source"])
        return [r for r in history if r["epoch"] < curve[0]["epoch"]] + curve
    return curve


def summarize():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, help="Original full FKCB run directory")
    args = parser.parse_args()
    dst = Path("findings")
    dst.mkdir(exist_ok=True)
    backup = dst / "original_validation.json"
    if args.archive:
        backup.write_text(json.dumps(validation(args.archive), indent=2))
    runs = {"linear-fixed-42": json.loads(backup.read_text())}
    records = []
    for folder in sorted(Path("private/runs").glob("*/run.json")):
        m = json.loads(folder.read_text())
        tag = f"{m['head']}-{m['transfer']}-{m['seed']}"
        record = {k: m.get(k) for k in ("head", "transfer", "seed", "revision", "inputs",
                                        "status", "exit_code", "source", "seconds")}
        record.update(run=folder.parent.name, command=f"python explore.py {m['head']} {m['transfer']} --seed {m['seed']}")
        if m["source"]:
            record["command"] += " --resume private/runs/" + m["source"]
        records.append(record)
        if m["status"] == "complete":
            if tag in runs:
                raise ValueError("Duplicate completed run: " + tag)
            curve = trajectory(folder.parent)
            runs[tag] = curve
            (dst / f"{tag}.json").write_text(json.dumps(curve, indent=2))
    (dst / "runs.json").write_text(json.dumps(records, indent=2))
    best = {k: [r for r in rows if r["improved"]][-1] for k, rows in runs.items()}
    rows = []
    for tag, result in best.items():
        head, transfer, seed = tag.split("-")
        base = f"linear-fixed-{seed}"
        refs = [base]
        if head == "matched":
            refs.append(f"interaction-fixed-{seed}")
        if head != "linear" and transfer != "fixed":
            refs.extend([f"{head}-fixed-{seed}", f"linear-{transfer}-{seed}"])
        for ref in refs:
            if ref not in best:
                continue
            for domain in DOMAINS:
                row = dict(model=tag, reference=ref, domain=domain, selected=result["epoch"],
                           rounds=len(runs[tag]))
                for k, v, old in zip(FIELDS, result["metrics"][domain], best[ref]["metrics"][domain]):
                    row[k+"_pct"] = v
                    row[k+"_pp"] = round(v-old, 2)
                    row[k+"_relative_pct"] = round(100*(v/old-1), 3) if old else ""
                rows.append(row)
        print(tag, result["epoch"], len(runs[tag]), result["metrics"]["Avg"])
    with (dst / "validation.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    summarize()

