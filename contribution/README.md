# 在 FedHCDR 上单独检验贡献调权

[结果和配对区间](聚合实测.md) · [原始汇总](results.json) · [FairFRL 来源](https://github.com/TimiBlueGPT/FairFRL/blob/4b643e843a4666f098d4e6f3506035c915fa6a91/fl.py)

本实验只移植调权思路。seed 42，各域保留相同的 256 名用户，以其验证正例和前 99 个缓存负例估计贡献。这些用户不参加选模和测试，训练集不变。其余用户为 FKCB 1642 人、豆瓣 1578 人。验证 MRR 选轮，恢复同轮模型与打分头。不要与全用户或时序表直接比较。

- size 按补齐批次的训练量加权。uniform 每轮保留 90% 旧权重，10% 向均匀权重移动。
- fair 在本地更新前计算低通分支探测损失的梯度，取其与共享用户卷积参数更新负方向的内积除以学习率。对域分数做 softmax，温度 500，分数和超过 10 万时乘以其 log1p。新权重占 10%，同时用于聚合共享参数与表示。每域每轮增加一个贡献标量，不提供差分隐私。
- scaled 将温度缩放换为域间标准化，检验分数尺度影响。该分数近似本域损失下降，无法直接衡量对其他域的收益。两个数据集上平均 MRR 增益的区间均覆盖零。

使用同级 [FedHCDR-Douban](https://github.com/LuciferTGQ/Federated-Cross-Domain-Recommendation/tree/bc788e20318d1f1b9e228d681c53a35b6a98c999)/work 及 FedHCDR复现/work/data 的原缓存。从本分支根目录运行，日志和权重保存在 private/agg。

```text
python -X utf8 contribution/run.py BMM-fair BMM-size BMM-uniform FKCB-fair FKCB-size FKCB-uniform
python -X utf8 contribution/run.py BMM-scaled FKCB-scaled
python -X utf8 contribution/results.py
```
