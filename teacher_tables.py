"""Collect training provenance, selected-checkpoint scores and equal-round diagnostics."""
import json
from pathlib import Path

from summarize import validation

base=Path("stage3")
def read(p):
    return json.loads(p.read_text(encoding="utf8"))
def fmt(row):
    return " / ".join(f"{v:.2f}" for v in row)
def write():
    experiments=[]
    for p in sorted(Path("private/stage3/runs").glob("*/run.json")):
        m=read(p); rec={k:m.get(k) for k in ("scene","seed","transfer","inputs","revision","rounds","status","seconds","source")}
        rec["id"]=p.parent.name
        rec["command"]=f"python explore.py matched {m['transfer']} --seed {m['seed']} --scene {m['scene']} --rounds {m['rounds']}"
        experiments.append(rec)
    (base/"runs.json").write_text(json.dumps(experiments,indent=2),encoding="utf8")
    results={p.stem:read(p) for p in sorted((base/"results").glob("*.json"))}
    lines=["# 教师来源实验明细","","每组三项依次为 MRR、HR@10 和 NDCG@10，单位为 %。all 包含全部原候选评估行，novel 仅含该用户在本域训练中未见过的目标。FKCB 取最佳验证轮，SCEC 固定第 12 轮。",""]
    for scene in ("FKCB","SCEC"):
        lines+=["## "+scene,"","| 教师 / 训练种子 | 选中/总轮 | 验证 all | 测试 all | 验证 novel | 测试 novel | 分钟 |","|---|---:|---:|---:|---:|---:|---:|"]
        for k,v in results.items():
            if k.startswith(scene):
                row=v["split"]
                lines+=["| "+" | ".join([k,f"{v['selected']}/{v['rounds']}",*(fmt(row[a]["Avg"][b]) for b in ("all","novel") for a in ("valid","test")),f"{v['seconds']/60:.1f}"])+" |"]
        lines+=[""]
    lines+=["## 同轮比较","","FKCB 表中取同种子所有列入模型共同拥有的最晚轮，避免训练长度不同掩盖早期方向。首轮尚未接收教师，检查原日志逐域指标。",""]
    for seed in (42,2026):
        group={k:v for k,v in results.items() if k.startswith("FKCB-") and k.endswith("-"+str(seed))}
        if not group:continue
        last=min(len(v["curve"]) for v in group.values())
        refs=[v["curve"][0]["metrics"] for v in group.values()]
        assert all(v==refs[0] for v in refs)
        lines+=["| 教师 / 种子 | 共同轮 | 验证平均 |","|---|---:|---:|"]
        for k,v in group.items():lines+=[f"| {k} | {last} | {fmt(v['curve'][last-1]['metrics']['Avg'])} |"]
        lines+=[""]
    (base/"指标明细.md").write_text("\n".join(lines),encoding="utf8")
if __name__=="__main__":
    write()

