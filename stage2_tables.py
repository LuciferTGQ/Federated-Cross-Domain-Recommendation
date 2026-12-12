"""Write domain-level results and the selected-round gate summaries for the report."""
import json
from pathlib import Path

stage = Path("stage2")
results=json.loads((stage/"summary.json").read_text())
runs=json.loads((stage/"runs.json").read_text())["training"]
timing={r["key"]:r["seconds"] for r in runs if r["status"]=="complete"}
lines=["# 第二阶段实验明细","", "数值依次为 MRR / HR@10 / NDCG@10，单位为 %。每个模型按四域等权验证 MRR 选择轮次。实验名依次给出场景、打分、迁移方式和训练种子。",""]
for mode, name in (("valid","验证"),("test","同轮测试")):
    lines+=["## "+name,""]
    for scene,domains in [("FKCB",["Food","Kitchen","Clothing","Beauty"]),("SCEC",["Sports","Clothing","Elec","Cell"])]:
        lines+=["### "+scene,"","| 模型 | 最佳/总轮 | 平均 | "+" | ".join(domains)+" | 新训练分钟 |","|---|---:|---:|---:|---:|---:|---:|---:|"]
        for key,v in results.items():
            if not key.startswith(scene) or mode not in v:
                continue
            row=[" / ".join(f"{x:.2f}" for x in v[mode][d]) for d in ["Avg",*domains]]
            seconds=timing.get(key)
            lines.append("| "+" | ".join([key,f"{v['best']}/{v['rounds']}",*row,f"{seconds/60:.1f}" if seconds else "既有记录"])+" |")
        lines.append("")
lines+=["续训的用时仅包含成功的续训进程，首段的工作量由原日志记录。各域和整体相对对应对照的绝对及相对差见 summary.json。",""]
for f in sorted((stage/"gates").glob("*.json")):
    rows=json.loads(f.read_text())["rows"]
    key=f.stem
    best=results[key]["best"]
    lines+=["## "+key+" 的训练统计","","第 "+str(best)+" 轮。每个数值按该组训练样本平均，组内依次为低、中、高活跃用户。","","| 领域 | 冲突比例 | 需求尺度上限 | 实际门值 |","|---|---:|---:|---:|"]
    for d in ["Food","Kitchen","Clothing","Beauty"]:
        subset=sorted((x for x in rows if x[0]==best and x[1]==d),key=lambda x:x[2])
        lines.append("| "+d+" | "+" | ".join(" / ".join(f"{x[i]:.3f}" for x in subset) for i in (5,6,7))+" |")
    lines.append("")
(stage/"指标明细.md").write_text("\n".join(lines),encoding="utf-8")
