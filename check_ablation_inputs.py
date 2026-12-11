"""Verify that FKCB FedHCDR and its gamma=0 control received identical data and graphs."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import torch


def graph_digest(tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        tensor = tensor.cpu()
        digest.update(f"{tensor.layout} {tensor.dtype} {tuple(tensor.shape)}\n".encode())
        if tensor.is_sparse:
            tensor = tensor.coalesce()
            arrays = (tensor.indices(), tensor.values())
        else:
            arrays = (tensor,)
        for array in arrays:
            digest.update(array.contiguous().numpy().tobytes())
    return digest.hexdigest()


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=("snapshot", "verify"))
args = parser.parse_args()
root = Path("work/data")
snapshot = Path("acquisition/FKCB_ablation_inputs.json")
actual = {}
for domain in sorted(root.glob("*_FKCB")):
    for path in sorted((domain / "prep_data").glob("HL_HF_*_data.pkl")):
        with path.open("rb") as stream:
            if path.name == "HL_HF_graph_data.pkl":
                checksum = graph_digest(pickle.load(stream))
            else:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        actual[path.relative_to(root).as_posix()] = checksum
assert len(actual) == 16
if args.mode == "snapshot":
    with snapshot.open("x", encoding="utf8") as out:
        json.dump(actual, out, indent=2, sort_keys=True)
else:
    expected = json.loads(snapshot.read_text(encoding="utf8"))
    changed = [key for key in actual.keys() | expected.keys() if actual.get(key) != expected.get(key)]
    if changed:
        raise ValueError(f"Differing FKCB inputs: {sorted(changed)}")
print(f"{args.mode}: 12 interaction caches and 4 graph digests, FKCB.")
