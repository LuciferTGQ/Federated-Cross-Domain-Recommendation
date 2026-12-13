"""Run a federated control in a fresh directory. Select by validation only."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from prepare import SCENES, digest

root = Path(__file__).resolve().parent
private = root / "private"
parser = argparse.ArgumentParser()
parser.add_argument("head", choices=["linear", "interaction", "matched"])
parser.add_argument("transfer", choices=["fixed", "off", "sparse", "shift", "external", "local", "peer", "choose", "choiceroll", "ownpeer", "rand17", "rand73", "peershift", "aligned", "signgate", "placebo"])
parser.add_argument("--seed", type=int, default=42, help="Training seed. Scenario samples and graph fixed to seed 42.")
parser.add_argument("--resume", type=Path, help="Previous exploration run directory")
parser.add_argument("--scene", choices=SCENES, default="FKCB")
parser.add_argument("--rounds",type=int,default=60)
parser.add_argument("--residual",action="store_true")
args = parser.parse_args()
if args.scene != "FKCB":
    private = private / args.scene
lam, gamma = {"FKCB": ("2", "2"), "SCEC": ("3", "1")}[args.scene]
inputs = json.loads((private / "inputs.json").read_text())
for name, expected in inputs.items():
    folder = private if name == "post-prep.pt" else private / "data"
    if digest(folder / name) != expected:
        raise ValueError(f"Changed input: {name}")
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "work", "explore.py", "prepare.py"], check=True)
key = f"{args.head}-{args.transfer}-{args.seed}"
if args.residual:
    key="residual-"+key
if args.scene != "FKCB":
    key = args.scene + "-" + key
out = root / "private" / "stage4" / "runs" / (key + "-" + time.strftime("%Y%m%d-%H%M%S"))
identity = dict(rounds=args.rounds, scene=args.scene, head=args.head, transfer=args.transfer, seed=args.seed,
                inputs=digest(private / "inputs.json"), revision=revision)
if args.residual:
    identity["residual"]=True
    evidence_dir=root/"private/stage4/target-models"/args.scene
    identity["evidence_sha"]={d:digest(evidence_dir/(d+"-smooth-offset.pt")) for d in SCENES[args.scene]}
if args.resume:
    source = json.loads((args.resume / "run.json").read_text())
    if any(source.get(k, "FKCB" if k == "scene" else None) != v for k, v in identity.items()):
        parser.error("Resume requires identical source, inputs and settings")
    if not (args.resume / "weights/round-state.pt").exists():
        parser.error("Missing round checkpoint")
out.mkdir(parents=True)
if args.resume:
    shutil.copytree(args.resume / "weights", out / "weights")
cmd = [sys.executable, "-u", str(root / "work/main.py"), "--method", "FedHCDR",
       "--seed", str(args.seed), "--num_round", str(args.rounds), "--local_epoch", "3", "--batch_size", "1024",
       "--eval_interval", "1", "--frac", "1", "--lr", "0.001", "--lam", lam, "--gamma", gamma,
       "--transfer", args.transfer, "--model_id", f"seed{args.seed}",
       "--checkpoint_dir", str(out / "weights"), "--log_dir", str(out / "log"),
       "--load_prep", "--validation_only"]
if args.residual:
    cmd.extend(["--evidence_dir",str(evidence_dir)])
if args.rounds != 60:
    cmd.extend(["--es_patience",str(args.rounds+1)])
if args.seed == 42:
    cmd.append("--replay_prep")
if args.head in ("interaction", "matched"):
    cmd.append("--interaction")
if args.head == "matched":
    cmd.append("--matched")
cmd.extend(SCENES[args.scene])
meta = dict(**identity, argv=cmd, source=args.resume.name if args.resume else None,
            start=time.time(), status="running")
record = out / "run.json"
record.write_text(json.dumps(meta, indent=2))
print(out.name, flush=True)
with (out / "console.log").open("wb") as log:
    code = subprocess.call(cmd, cwd=private, stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PYTHONHASHSEED=str(args.seed),
                                    FEDHCDR_RESUME="1" if args.resume else "0"))
meta.update(seconds=time.time()-meta["start"], status="failed" if code else "complete", exit_code=code)
record.write_text(json.dumps(meta, indent=2))
print(out.name, meta["status"], flush=True)
sys.exit(code)

