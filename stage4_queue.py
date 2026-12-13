"""Evaluate the frozen candidate and its controls. Cache each completed split exactly once."""
import argparse
import subprocess
import sys
from pathlib import Path


def evaluate(run,scene,archived=False):
    for split in ("valid","test"):
        out=Path("stage4/confirm")/run.name/(split+".json")
        if out.is_file():continue
        cmd=[sys.executable,"-u","likelihood_experiment.py",str(run),"--scene",scene,"--split",split]
        if archived:cmd.append("--archived")
        subprocess.run(cmd,check=True)


def existing():
    old=Path("private/stage2/runs")
    for pat in ("matched-peer-42-*","matched-peer-2026-*","matched-fixed-2026-*","linear-fixed-2026-*"):
        p,=old.glob(pat);evaluate(p,"FKCB")
    for pat in ("matched-fixed-42-*","matched-off-42-*"):
        p,=Path("private/runs").glob(pat);evaluate(p,"FKCB")
    p,=old.glob("SCEC-matched-fixed-42-*");evaluate(p,"SCEC")
    p,=Path("private/stage3/runs").glob("SCEC-matched-peer-42-*");evaluate(p,"SCEC")
    arch=Path("../FedHCDR复现/runs")
    for scene,name in [("FKCB","formal-FKCB-FedHCDR-20261207-204401"),("SCEC","formal-SCEC-FedHCDR-20261207-210750"),
                       ("SGHT","formal-SGHT-FedHCDR-20261208-140823")]:
        evaluate(arch/name,scene,True)

if __name__=="__main__":
    import json
    p=argparse.ArgumentParser();p.add_argument("--new",action="store_true");args=p.parse_args()
    if args.new:
        for f in sorted(Path("private/stage4/runs").glob("*/run.json")):
            m=json.loads(f.read_text())
            if m["status"]=="complete":evaluate(f.parent,m["scene"])
    else:existing()

