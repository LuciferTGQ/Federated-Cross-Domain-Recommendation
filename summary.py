"""Generate the experiment overview from training logs and paper tables."""
import csv
import re
from pathlib import Path
from report import main


def read_csv(name):
    with open(name, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def log_text(run):
    log = next((Path("runs") / run["run"] / "log").rglob("*.log"), None)
    return log.read_text(errors="replace") if log else ""


def history(run, by_id):
    text = log_text(run)
    parts = re.split(r"Epoch(\d+) Valid:", text)
    best = {int(n): "Validation score increased" in block for n, block in zip(parts[1::2], parts[2::2])}
    seconds = float(run["seconds"]) if run["seconds"] else None
    if run["action"] == "resume":
        start = re.search(r"Resuming from round (\d+)", text)
        if start:
            prior, prior_seconds = history(by_id[run["source_run"]], by_id)
            best = {n: saved for n, saved in prior.items() if n < int(start[1])} | best
            if seconds is not None and prior_seconds is not None:
                seconds += prior_seconds
    return best, seconds


main()
runs = read_csv("runs.csv")
by_id = {r["run"]: r for r in runs}
measured = read_csv("results.csv")
reference = read_csv("paper_results.csv")
keys = ("MRR", "HR10", "NDCG10")
states = {"complete": "完成", "failed": "异常终止", "running": "运行中"}
lines = ["# 正式实验与论文对照", "",
         "每项按 **MRR / HR@10 / NDCG@10** 排列。实测值来自结构化日志的 Test 段，四域等权，单位为 %。差值为实测减论文，单位为百分点。所有训练使用 seed 42。", "",
        ]
headers = ["| 场景 | 方法 | 运行状态 | 最后验证轮 / 最佳轮 | 实测（%） | 论文（%） | 差值（百分点） | 累计运行分钟 | 原始记录 |",
           "|---|---|---|---:|---|---|---|---:|---|"]


def triple(row, prefix, suffix, signed=False):
    values = [row.get(prefix + key + suffix) for key in keys]
    if not all(v not in (None, "") for v in values):
        return "—"
    return " / ".join(format(float(v), "+.2f" if signed else ".2f") for v in values)


formal = [r for r in runs if r["mode"] == "formal" and r["action"] != "eval"]
def section(run):
    if run["status"] == "failed":
        return "未完成测试的运行"
    if run["method"] == "FedHCDR":
        return "FedHCDR 主结果"
    if run["method"] in ("LocalHF", "FedHF", "FedHCDR-noHCL"):
        return "消融对照（论文表 5）"
    return "对比基线"


sections = {name: [] for name in ("FedHCDR 主结果", "对比基线", "消融对照（论文表 5）", "未完成测试的运行")}
for r in formal:
    key = r["run"]
    result = next((v for v in measured if v["run"] == key and v["domain"] == "Avg"), {})
    paper_model = "NeuMF" if r["method"] == "LocalMF" else r["method"]
    paper_row = next((v for v in reference if (v["scenario"],v["model"],v["domain"]) == (r["scenario"],paper_model,"Avg")), {})
    paper = triple(result, "paper_", "_pct") if result else triple(paper_row, "", "_pct")
    rounds, seconds = history(r, by_id)
    state = states[r["status"]] + ("（续训）" if r["action"] == "resume" else "")
    selection = f"{max(rounds, default='—')} / {max((n for n, saved in rounds.items() if saved), default='—')}"
    row = [r["scenario"], r["method"], state, selection, triple(result,"","_pct"), paper, triple(result,"delta_","_pp",True),
           f"{seconds/60:.1f}" if seconds is not None else "—", f"[配置](runs/{key}/run.json) · [日志](runs/{key}/console.log)"]
    sections[section(r)].append("| " + " | ".join(row) + " |")
for heading, table_rows in sections.items():
    if table_rows:
        lines.extend(["", "## " + heading, "", *headers, *table_rows])

missing = [sc for sc in ("FKCB","SCEC","SGHT") if not any(r["scenario"] == sc and r["method"] == "FedHCDR" and r["status"] == "complete" for r in formal)]
lines += ["", ("尚待完成的 FedHCDR 场景为 " + "、".join(missing) + "。" if missing else "三个场景的 FedHCDR 已完成正式测试。") + "LocalMF 对照主表 NeuMF，FedMF 无对应论文行。LocalHF、FedHF 和 FedHCDR-noHCL 对照表 5 的四域平均；后两项按作者单分支实现和 γ=0 配置映射。逐域结果见 [results.csv](results.csv)，主表原值见 [paper_results.csv](paper_results.csv)。",
          "", "续训行的验证轮数和最佳轮包含断点以前的历史。累计运行时间相加源进程与续训进程的实际用时，含构图、重启开销与末次测试，排除停电间隔。前一段的耗时已经计入续训行，计算总耗时请勿相加两行。", "",
          "## 冒烟与单独复测", "", "FKCB 冒烟使用 16 名对齐用户，训练两轮、本地一轮。eval 为只加载权重测试，resume 为从已保存轮次恢复。", "",
          "| 运行 | 操作 | 状态 | 用时（秒） |", "|---|---|---|---:|"]
for r in runs:
    if r["mode"] == "smoke" or r["action"] == "eval":
        lines.append(f"| [{r['run']}](runs/{r['run']}/run.json) | {r['action']} | {states[r['status']]} | {float(r['seconds'] or 0):.1f} |")
lines += ["", "## 分域差异", "", "每组正式主表对照中绝对差最大的单项如下。种子、环境、候选负例或打分头均可能影响结果，单次训练无法估计各自的贡献。", "",
          "| 场景 / 方法 | 域 | 指标 | 实测（%） | 论文（%） | 差值（百分点） |", "|---|---|---|---:|---:|---:|"]
for r in formal:
    choices = [(abs(float(v[f"delta_{k}_pp"])), v, k) for v in measured if v["run"] == r["run"] and v["domain"] != "Avg" for k in keys if v[f"delta_{k}_pp"] != ""]
    if choices:
        _, v, k = max(choices, key=lambda entry: entry[0])
        fields = [r["scenario"] + " / " + r["method"], v["domain"], k, v[k+"_pct"], v["paper_"+k+"_pct"], v["delta_"+k+"_pp"]]
        lines.append("| " + " | ".join(fields) + " |")
Path("实验汇总.md").write_text("\n".join(lines) + "\n", encoding="utf8")

