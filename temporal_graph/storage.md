# 历史实验的空间管理

适用于从 6c79558 继续的实验。项目根目录为 FedCDR-Compare。使用原有虚拟环境与 GPU，PowerShell 可先执行下列设置。

```powershell
$env:PYTHONUTF8='1'
$env:SEQ_CORPUS='douban'
$env:FLOW_DEVICE='cuda'
$env:REFERENCE_CUDA='1'
$env:OMP_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$python=(Get-Item -LiteralPath '..\FedHCDR复现\.venv\Scripts\python.exe').FullName
```

## 需要重放历史大矩阵时

当前可靠性实验使用旧排名、校准器、前缀、最终权重及候选特征，正常执行不需要恢复整批全目录矩阵。每个文件的实际恢复参数见本地 `private/storage_6c79558/proposed.csv`。将其中的 python 替换为 `& $python`。下列命令按需选择。

```powershell
# 只重建指定年度和领域的 knn、forward，保留 prior
& $python temporal_graph/renew_restore.py 2018 Books
# 只从指定的八轮 last.pt 导出 logits，不重训
& $python temporal_graph/renew_restore.py 2018 Books 42 --logits-only
# 同时补齐指定条件缺少的三张表
& $python temporal_graph/renew_restore.py 2018 Books 42
# 重新算旧扩目录的三种子评分，已存在的矩阵跳过
& $python temporal_graph/shift_cache.py expanded:42 expanded:2026 expanded:2027
# 如确实需要第一轮续训状态，独立复算，输出至 private/recovered_bridge
& $python temporal_graph/bridge_recover.py douban Movie 42 local
```

- renew 的 done.json 和 prior.npz 都会使原脚本跳过部分工作。恢复命令直接使用已保存的快照和模型，不删除完成标记。保留原始 query.npz、raw.npy、local.npz 和逐用户监督证据。重算时沿用原训练模块启用的 TF32。GPU 归约可能引起少数尾部并列商品名次变化，重新导出另存 raw_replayed.npy。引用历史数值应使用原始记录。
- 2018 年 CDs_and_Vinyl、种子 42 的恢复核对覆盖 869 条查询。禁用 TF32 使 615 条名次变化。使用原精度后仅 1 条尾部名次变化，前十命中未变。两张统计表在该场景逐块完全一致。其他组合未逐张重建。
- 新的 renew 训练默认只写权重、查询和排名。如重新从头运行旧全目录流水线，先设置 `$env:FEDCDR_STORE_DENSE='1'` 并确认有足够空间，结束后清空该变量。单独恢复已归档的文件用上面的命令。对旧的全量评估或重建 trust 输入，缺少大矩阵时会提示对应恢复命令。
- stability/expanded 依赖旧时序模型、relations/expanded 的统计分和 personal/expanded 的时间分。以上均保留。第 3 期额外留存每条查询的全目录与采样排名、账号、行号、目标，4、5 期本来就有逐查询结果。bridge 已完成两轮的实验保留最终 model.pt、完整记录及依赖，仅清理第一轮的中间状态。独立重算的首轮 model.pt 不应用于替换最终模型。

## 本机归档

清单、统计和验证排名均在 `private/storage_6c79558`。proposed.csv 是清理前的逐文件清单，removed.csv 记录实际移除项，before.json 与 after.json 为盘符统计。storage_inventory.py 只做归档和核对，不执行删除。原始数据、用户标识、逐查询记录、训练日志、模型和重量级缓存不随代码提交。
