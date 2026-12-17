# 联邦跨域推荐 · FedHCDR

本仓库记录基于隐式反馈的联邦跨域推荐实验。上游为 [orion-orion/FedHCDR](https://github.com/orion-orion/FedHCDR/tree/abe657b1da2a400384834c885601271587925159)，采用 [Apache 2.0](work/LICENSE)。原论文为 [Zhang 等，ECML PKDD 2024](https://arxiv.org/abs/2403.02630)。

## 当前研究分支

[复现选型实测](复现选型实测.md) 汇总原数据、近似重建与第三方适配结果。另见[全部分域结果](comparison/逐场景实测.md)与[复核命令](comparison/复核命令.md)。

[阶段研究报告](阶段研究报告.md)包含 FedGCDR 适配、选型与跨域贡献检验。另见[逐域实验](study/实验对照.md)、[文献分析](study/文献与研究边界.md)及[运行方法](study/运行与复核.md)。原版数据、用户级结果和模型权重均未上传。

## 复现版本

- [实验汇总](实验汇总.md) 与 [运行索引](runs.csv) 对应本地归档的运行 ID。结果用百分数表示，正式实验与冒烟、续训和独立复测按 action、mode 识别。权重和日志路径相对本地复现根目录。
- [复现说明](复现说明.md) 描述原始本地目录和配置。[源码导读](源码导读.md) 对照论文和上游代码。
- work 为复现用源码。对 client、dataset、fl、local_graph、main 的修改及新增的两个模块详见 [兼容性补丁](compatibility.patch)，涉及显存控制、图计算、测试打分头归档和断点续训。
- 新检出时按复现说明装依赖，创建 work/data，执行 python fetch.py 和 python audit.py，再运行 python run.py formal FKCB FedHCDR。原始数据与派生缓存、权重、原始日志、论文正文、环境目录由本机管理。检查上游差异需自行检出上述提交到 official。重建历史报表还需本地 runs 与论文的 pdftotext -layout 文本 paper.txt。

## 探索分支的重现方式

在 explore/fkcb-transfer 分支中，先阅读[第一阶段报告](第一阶段报告.md)。原复现快照由 main 与 baseline-reproduced 标签保存。以下路径均相对项目根目录。实验使用与复现记录一致的 Python 3.11.5 和 PyTorch 2.5.1+cu121 环境。

1. 如已有可信的原版 FKCB、seed 42 的预处理目录，直接用它作为下面第一条命令的参数。建议在独立检出中重新执行，以便保留归档的 findings 表格。新检出时先按上文获取数据并生成原版缓存。请仅加载自己生成的本地 pickle 和检查点。
2. prepare.py 将 FKCB 交互、候选和图缓存复制到独立的 private/data，检查原始文本的 SHA-256，并按原顺序重放一次采样和图扰动，校验 12 份交互缓存和四域掩码。后续训练直接读取校验过的缓存和随机状态。使用别的输入时应另建工作区。
3. 每个命令新建 private/runs 下的目录，含 run.json、console.log、log 与 weights。核对已提交的训练代码后运行。seed 42 使用预处理后的随机状态；如指定其他训练种子，缓存固定为 42，训练随机流使用新种子。迁移选项 off 仅去除全局到本地高通分支的损失。
4. 续训时在原命令后加 --resume private/runs/来源目录名。保持 Git 提交和配置一致（旧断点请在对应提交运行）。首轮及后续每三轮保存一次 round-state.pt。每次验证 MRR 改善时额外保存同轮验证打分头，训练结束跳过测试。全程记录可在 findings/runs.json 中定位，validation.csv 使用四舍五入后的原始日志计算差值。

~~~powershell
python prepare.py ../FedHCDR复现/work/data
python explore.py linear sparse
python explore.py interaction fixed
python explore.py linear off
python explore.py matched fixed
python explore.py matched off
python summarize.py
~~~

归档基线的验证曲线已收录为 findings/original_validation.json。自有归档可以用 python summarize.py --archive 原版运行目录 重新提取。运行 diagnose.py 权重子目录 输出路径 时传入含 client0.pt 至 client3.pt 的目录。复现阶段保存的末轮头使用 --archived，探索阶段配合最佳轮 .valid-scorer，相加后内积用 --interaction，分支内内积用 --matched。共同候选和流行度诊断仅使用训练与验证数据。结果文件采用独立文件名。

### 冻结后的单次测试

在探索训练全部结束后，用对应的 private/runs/运行目录 作参数。只对 matched fixed 和 matched off 执行。命令会在独立的 private/confirmation 下复制权重，从最近的轮次断点恢复，重放末尾轮次，取末轮打分头。它先比对逐轮验证日志，再用最佳主模型与末轮打分头组合做一次测试。若同名确认目录已存在，程序会停止以防覆盖。确认记录的 run.json 记录了实际命令。测试结果和各域相对原版的变化存入 [test.csv](findings/test.csv)。

~~~powershell
python confirm.py private/runs/matched-fixed-42-20261211-160405
python confirm.py private/runs/matched-off-42-20261211-162213
python confirmation_report.py
~~~

以上使用本次运行 ID，重新训练时替换目录名。归档的核对输出见 [confirmation.json](findings/confirmation.json)。离线分支配对诊断的命令为 python paired.py 权重子目录 本地输出文件.json，输入 interaction fixed 的最佳权重与验证打分头。只在本地管理 private/。原实验的终端输出在相同运行目录的 console.log，最佳权重与同轮打分头在 weights/domain_FKCB/FedHCDR_seed42 下，验证曲线和去除本机路径后的配置见 [findings](findings/)。

[豆瓣时序数据与运行](sequential/数据与运行.md) · [时序推荐实测](sequential/豆瓣逐域实测.md) · [FedHCDR 贡献调权](contribution/README.md)

[商城时序实验与三个来源的选型对照](shop/README.md)

[MYbank 双域实测、商城品类核对与三组组合对照](bank/README.md)
