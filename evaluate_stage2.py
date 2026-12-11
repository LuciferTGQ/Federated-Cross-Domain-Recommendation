"""Single-use test replay from best-validation main model and scorer, in isolation."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from prepare import digest

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path, nargs="+")
args = parser.parse_args()
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "work", "evaluate_stage2.py"], check=True)
for folder in args.run:
    meta = json.loads((folder / "run.json").read_text())
    assert meta["status"] == "complete"
    scene = meta.get("scene", "FKCB")
    base = root / "private"
    if scene != "FKCB":
        base /= scene
    manifest = base / "inputs.json"
    assert digest(manifest) == meta["inputs"]
    for key, value in json.loads(manifest.read_text()).items():
        assert digest((base if key == "post-prep.pt" else base / "data") / key) == value
    out = root / "private/stage2/evaluation" / folder.name
    weights = out / "weights" / ("domain_" + scene) / ("FedHCDR_seed" + str(meta["seed"]))
    weights.mkdir(parents=True)
    hashes = {}
    for i in range(4):
        prefix = f"client{i}.pt"
        for suffix in ("", ".valid-scorer"):
            src = folder / weights.relative_to(out) / (prefix + suffix)
            dst = weights / (prefix + (".test-scorer" if suffix else ""))
            shutil.copyfile(src, dst)
            hashes[src.name] = digest(dst)
    cmd = [sys.executable, "-u", str(root / "work/main.py"), "--do_eval", *meta["argv"][3:]]
    for arg, name in (("--log_dir", "log"), ("--checkpoint_dir", "weights")):
        cmd[cmd.index(arg)+1] = str(out / name)
    record = dict(source=folder.name, inputs=meta["inputs"], revision=revision,
                  status="running", hashes=hashes, start=time.time(), argv=cmd)
    target = out / "run.json"
    target.write_text(json.dumps(record, indent=2))
    with (out / "console.log").open("wb") as log:
        status = subprocess.call(cmd, cwd=base, stdout=log, stderr=subprocess.STDOUT,
                                 env=dict(os.environ, PYTHONHASHSEED=str(meta["seed"]), FEDHCDR_RESUME="0"))
    record.update(seconds=time.time()-record["start"], status="failed" if status else "complete")
    target.write_text(json.dumps(record, indent=2))
    print(folder.name, record["status"], flush=True)
    if status:
        sys.exit(status)
