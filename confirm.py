"""Recover the terminal scorer from an FKCB round checkpoint, verify replay, then test once."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

from prepare import digest
from summarize import validation

parser = argparse.ArgumentParser()
parser.add_argument("source", type=Path)
args = parser.parse_args()
src = args.source.resolve()
meta = json.loads((src / "run.json").read_text())
assert meta["status"] == "complete" and meta["head"] == "matched" and meta["seed"] == 42
assert meta["transfer"] in {"fixed", "off"}
private = Path("private").resolve()
manifest = private / "inputs.json"
assert digest(manifest) == meta["inputs"]
for name, expected in json.loads(manifest.read_text()).items():
    path = private / name if name == "post-prep.pt" else private / "data" / name
    assert digest(path) == expected
out = private / "confirmation" / src.name
out.mkdir(parents=True)
shutil.copytree(src / "weights", out / "weights")
cmd = [sys.executable, "-u", str(Path("work/main.py").resolve()), *meta["argv"][3:]]
cmd[cmd.index("--checkpoint_dir")+1] = str(out / "weights")
info = dict(source=src.name, revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            inputs=meta["inputs"], start=time.time(), status="replay")
record = out / "run.json"


def run(stage, options):
    argv = cmd.copy()
    argv[argv.index("--log_dir")+1] = str(out / stage / "log")
    argv[3:3] = options
    info[stage] = argv
    info["status"] = stage
    record.write_text(json.dumps(info, indent=2))
    with (out / (stage+".log")).open("xb") as stream:
        subprocess.run(argv, check=True, cwd=private, stdout=stream, stderr=subprocess.STDOUT,
                       env=dict(os.environ, PYTHONHASHSEED="42", FEDHCDR_RESUME="1" if stage=="replay" else "0"))


try:
    run("replay", ["--save_last_scorer"])
    actual, expected = validation(out / "replay"), validation(src)
    if not actual or actual != expected[-len(actual):]:
        raise ValueError("Validation trajectory differs. Test skipped.")
    info["verified_rounds"] = [r["epoch"] for r in actual]
    print(src.name, info["verified_rounds"], "validation replay matches", flush=True)
    run("test", ["--do_eval"])
    info["status"] = "complete"
except Exception:
    info["status"] = "failed"
    raise
finally:
    info["seconds"] = time.time()-info["start"]
    record.write_text(json.dumps(info, indent=2))

