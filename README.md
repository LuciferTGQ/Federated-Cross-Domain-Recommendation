# 联邦跨域推荐 · FedHCDR

本仓库记录基于隐式反馈的联邦跨域推荐实验。上游为 [orion-orion/FedHCDR](https://github.com/orion-orion/FedHCDR/tree/abe657b1da2a400384834c885601271587925159)，采用 [Apache 2.0](work/LICENSE)。原论文为 [Zhang 等，ECML PKDD 2024](https://arxiv.org/abs/2403.02630)。

## 豆瓣三域验证

本分支从原版标签独立建立。请先看[豆瓣三域基线验证](豆瓣三域基线验证.md)和[逐域结果、配对差值及运行记录](豆瓣实验明细.md)。豆瓣数据与 Amazon 权重不混用。以下内容保留原版复现记录，Amazon 复跑请切回 baseline-reproduced。

## 复现版本

- [实验汇总](实验汇总.md) 与 [运行索引](runs.csv) 对应本地归档的运行 ID。结果用百分数表示，正式实验与冒烟、续训和独立复测按 action、mode 识别。权重和日志路径相对本地复现根目录。
- [复现说明](复现说明.md) 描述原始本地目录和配置。[源码导读](源码导读.md) 对照论文和上游代码。
- work 为复现用源码。对 client、dataset、fl、local_graph、main 的修改及新增的两个模块详见 [兼容性补丁](compatibility.patch)，涉及显存控制、图计算、测试打分头归档和断点续训。
- 新检出时按复现说明装依赖，创建 work/data，执行 python fetch.py 和 python audit.py，再运行 python run.py formal FKCB FedHCDR。原始数据与派生缓存、权重、原始日志、论文正文、环境目录由本机管理。检查上游差异需自行检出上述提交到 official。重建历史报表还需本地 runs 与论文的 pdftotext -layout 文本 paper.txt。
