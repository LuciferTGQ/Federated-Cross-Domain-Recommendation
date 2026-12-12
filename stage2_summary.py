"""Export sanitized records. Does not import the training stack or access model inputs."""
from pathlib import Path
import argparse
import json
import re

from summarize import validation, trajectory

dst = Path("stage2")
root = Path("private/stage2")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def test_metrics(folder):
    log = next((folder / "log").rglob("*.log")).read_text(errors="replace")
    assert log.count(" | Test:") == 1
    rows = [s.split(" | ", 1)[1] for s in log.split(" | Test:\n")[1].splitlines()[:7]]
    result = {"Avg": [float(s.split()[-1]) for s in rows[:3]]}
    for row in rows[3:]:
        result[row.split()[0]] = [float(v) for v in re.findall(r"0\.\d+", row)]
    assert len(result) == 5 and all(len(v) == 3 for v in result.values())
    return {k: [round(100*x, 2) for x in v] for k, v in result.items()}


def compare(values, reference):
    return {key: dict(pp=[round(a-b, 3) for a,b in zip(row, reference[key])],
                      relative_pct=[round(100*(a/b-1), 3) if b else None for a,b in zip(row, reference[key])])
            for key, row in values.items()}


def peer_stats(folder):
    rows = []
    log = next((folder / "log").rglob("*.log")).read_text(errors="replace")
    for epoch, domain, blob in re.findall(r"PeerStats (\d+) (\w+) (\[.*\])", log):
        for group, stats in enumerate(json.loads(blob)):
            n = int(stats[-1])
            if n:
                rows.append([int(epoch), domain, group, n] + [round(x/n, 10) for x in stats[:-1]])
    return rows


def summarize(archive):
    curves = {f"FKCB-{k}": read(Path("findings") / name) for k, name in (
        ("linear-fixed-42", "original_validation.json"), ("matched-fixed-42", "matched-fixed-42.json"),
        ("matched-off-42", "matched-off-42.json"))}
    scec = dst / "SCEC-original-validation.json"
    if archive:
        save(scec, validation(archive))
    if scec.exists():
        curves["SCEC-linear-fixed-42"] = read(scec)
    records, tests, confirms = [], {}, []
    for f in sorted((root / "runs").glob("*/run.json")):
        m = read(f)
        scene = m.get("scene", "FKCB")
        tag = f"{scene}-{m['head']}-{m['transfer']}-{m['seed']}"
        rec = {k: m.get(k) for k in ("revision", "inputs", "status", "exit_code", "source", "seconds")}
        rec.update(run=f.parent.name, key=tag,
                   command=f"python explore.py {m['head']} {m['transfer']} --seed {m['seed']} --scene {scene}")
        if m["source"]:
            rec["command"] += " --resume private/stage2/runs/" + m["source"]
        records.append(rec)
        if m["status"] == "complete":
            if tag in curves:
                raise ValueError("Ambiguous run " + tag)
            curves[tag] = trajectory(f.parent)
            save(dst / "curves" / (tag+".json"), curves[tag])
            stats = peer_stats(f.parent)
            if stats:
                save(dst / "gates" / (tag+".json"), {
                    "columns": ["round", "domain", "tercile", "events", "cos", "conflict", "cap",
                                "weight", "grad_rec", "grad_transfer"], "rows": stats})
    for f in sorted((root / "evaluation").glob("*/run.json")):
        m = read(f)
        src = m["source"]
        folder = root / "runs" / src
        if not folder.exists():
            folder = Path("private/runs") / src
        origin = read(folder / "run.json")
        key = f"{origin.get('scene','FKCB')}-{origin['head']}-{origin['transfer']}-{origin['seed']}"
        rec = {k:m.get(k) for k in ("revision", "source", "inputs", "status", "hashes", "seconds")}
        rec.update(key=key, command="python evaluate_stage2.py " + folder.as_posix())
        confirms.append(rec)
        if m["status"] == "complete":
            tests[key] = test_metrics(f.parent)
    save(dst / "runs.json", dict(training=records, evaluation=confirms))
    results = {}
    for tag, rows in curves.items():
        best = [r for r in rows if r["improved"]][-1]
        info = dict(best=best["epoch"], rounds=len(rows), valid=best["metrics"])
        if tag in tests:
            info["test"] = tests[tag]
        results[tag] = info
        print(tag, info["best"], len(rows), info["valid"]["Avg"], tests.get(tag,{}).get("Avg",""))
    for tag, info in results.items():
        scene, head, transfer, seed = tag.split("-")
        refs = ["linear-fixed"] if head == "matched" and transfer == "fixed" else []
        if transfer != "fixed":
            refs += ["matched-fixed", "matched-off"]
        if transfer in ("aligned", "signgate", "placebo", "peershift", "peer"):
            refs += ["matched-external", "matched-peer", "matched-aligned"]
        for ref in sorted(set(refs)):
            other = f"{scene}-{ref}-{seed}"
            if other == tag or other not in results:
                continue
            for mode in ("valid", "test"):
                if mode in info and mode in results[other]:
                    info.setdefault(mode+"_vs", {})[other] = compare(info[mode], results[other][mode])
    save(dst / "summary.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scec-archive", type=Path)
    summarize(parser.parse_args().scec_archive)
