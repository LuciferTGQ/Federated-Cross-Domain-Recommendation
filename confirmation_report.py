"""Collect the two frozen tests, their provenance and changes against FKCB seed 42."""
from pathlib import Path
import csv
import json
import re
from summarize import DOMAINS, FIELDS

old = "formal-FKCB-FedHCDR-20261207-204401"
with open("results.csv", encoding="utf-8-sig") as f:
    reference = {row["domain"]: [float(row[k+"_pct"]) for k in FIELDS]
                 for row in csv.DictReader(f) if row["run"] == old}
assert len(reference) == 5
data = {"linear-fixed-42": reference}
records = []
for f in sorted(Path("private/confirmation").glob("*/run.json")):
    meta = json.loads(f.read_text())
    assert meta["status"] == "complete"
    records.append({k: meta[k] for k in ("source", "status", "revision", "seconds", "verified_rounds", "inputs")})
    text = next((f.parent / "test/log").rglob("*.log")).read_text()
    assert text.count(" | Test:") == 1
    lines = [line.split(" | ",1)[1] for line in text.split(" | Test:\n")[1].splitlines()]
    rows = {"Avg": [float(s.split()[-1]) for s in lines[:3]]}
    for line in lines[3:7]:
        rows[line.split()[0]] = [float(v) for v in re.findall(r"0\.\d+",line)]
    tag = meta["source"].rsplit("-",2)[0]
    data[tag] = {d: [round(100*x,2) for x in values] for d,values in rows.items()}
assert set(data) == {"linear-fixed-42", "matched-fixed-42", "matched-off-42"}
summary = []
for tag, rows in data.items():
    refs = ["linear-fixed-42"]
    if tag == "matched-fixed-42":
        refs.append("matched-off-42")
    for ref in refs:
        for d in DOMAINS:
            row = dict(model=tag,reference=ref,domain=d)
            for metric, value, base in zip(FIELDS, rows[d], data[ref][d], strict=True):
                row[metric+"_pct"] = value
                row[metric+"_pp"] = round(value-base,2)
                row[metric+"_relative_pct"] = round((value/base-1)*100,3)
            summary.append(row)
Path("findings/confirmation.json").write_text(json.dumps(records,indent=2))
with open("findings/test.csv","w",encoding="utf-8-sig",newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0])
    writer.writeheader()
    writer.writerows(summary)
for name, rows in data.items():
    print(name,rows)

