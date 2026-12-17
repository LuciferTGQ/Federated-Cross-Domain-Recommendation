# MYbank-CDR 双域验证

[AMID，WWW 2024](https://arxiv.org/abs/2311.04590) · [作者样本](https://github.com/WujiangXu/AMID/tree/086b9b335fef040f0188b1f75cf22b64ea247e84/mybank_dataset) · [统计和校验值](data.json) · [结果](双域实测.md)

采用作者公开的 loan_account_train100.csv 和 loan_account_test.csv，非全量线上数据。使用 domain_id 指定的目标域序列，按原顺序预测末项，不混用另一域的历史。公开文件不含绝对时间，不能声称按统一日期切分。没有复现 AMID 的模型或线上指标。

保留作者测试分组，训练中排除与测试重合的 343 个用户。剩余训练用户按 seed 42 抽 10% 作验证。训练去重留首次，取最近 16 项，迭代筛到每项至少 5 人、每人至少 4 项。验证和测试剔除末项重复、目录外或可用历史少于 2 项的样本。每条固定抽 999 个不同的未交互负例。最终训练 50099 条，测试 16639 条，适用于有历史和训练支持的目标。训练保留的双域目标用户为 335 人，未按 ID 传递个体记录。两域目录有 1918 个相同数字编码，未获跨域物品映射，不认定为同一商品，也不宣称物品集合语义互斥。

沿用[时序实现](../sequential/数据与运行.md)，两域等权，seed 42。FairFRL 使用验证数据估计贡献，并混合保存轮与停止轮参数，和 FedDCSR 存在选模差异。LocalDCSR 共享初始参数，之后无通信。未使用测试集优化权重。按原始用户 ID 配对区间仅反映测试样本波动。

在新副本按时序说明准备 private/FedDCSR、private/FairFRL 后运行。seq_bank_data.py 只缺文件时下载作者样本。原始输入、候选、日志和模型只留在 private。

```text
python -X utf8 seq_bank_data.py
python -X utf8 seq_douban.py --bank FedDCSR FedContrastVAE FedSASRec LocalDCSR FairFRL LocalSASRec
python -X utf8 seq_daily_results.py --bank
python -X utf8 seq_fusion.py bank
```

## 补充检查

- [商城分类](../shop/categories.json) 由 shop_categories.py 扫描 2019 年 10 月原文件。electronics 主体为手机，computers 主体为笔记本。三个一级类目的商品 ID 无交集，业务概念仍相关，只能代表单一平台的多品类实验。
- [FedDCSR 电影、图书、游戏场景](../comparison/seq-MBG.json) 用 python seq_fetch.py Movies Books Games 获取，核对与原文表 1 的规模。仍属 Amazon，不能算作独立来源。未在此场景训练。
- 组合诊断用同轮已保存模型，按每人全域物品目录分别将序列模型输出与物品余弦相似度之和标准化为零均值、单位标准差，再等权相加并对原候选排序。不传额外信息，不改训练。运行 seq_fusion.py 时可将 bank 换成 douban 或 shop，需有对应缓存和权重。重算与原日志的少量名次差异记录在 rank_mismatch_vs_training_log 中。两项旧数据已有测试结果，组合检验属探索性质。

## 选型证据

本次 MYbank 上 LocalSASRec 的 MRR 为 21.956%，FedContrastVAE 为 21.896%，FedDCSR 为 21.200%，FairFRL 为 20.522%。与无通信版的 MRR 差为 −0.043 个百分点，95% 用户区间 [−0.135, +0.052]。FairFRL 的 Jain 指数从 FedDCSR 的 0.9978 提至 0.9997，主要来自较强的账户域下降。作者代码不论是否存在服装域都读取第三个客户端的指标，本实验仅在两域副本中把这两处无关记录置空，不改调权、回滚和训练。

以下为 MRR（%），Cos 表示只用域内训练物品共现计算余弦相似度。每行可点击查看各域、三项指标及配对区间。

|任务|FedDCSR|Cos|FedDCSR + Cos|LocalDCSR + Cos|FedContrastVAE + Cos|
|---|---:|---:|---:|---:|---:|
|[豆瓣](fusion-douban.json)|5.978|5.728|6.818|6.774|6.672|
|[商城](fusion-shop.json)|12.212|14.767|15.158|15.091|15.258|
|[MYbank](fusion-bank.json)|21.200|19.823|21.084|21.065|20.924|

三个任务中，FedDCSR + Cos 相对 LocalDCSR + Cos 的 MRR 差值区间均覆盖零。序列网络与近邻打分融合在 [RecSys 2017](https://web-ainf.aau.at/pub/jannach/files/Conference_RecSys_2017.pdf) 已有先例。暂不作为联邦贡献。[FairFRL](https://doi.org/10.1145/3774904.3793003) 第 4.2.1 和 4.4.2 节沿用 FedDCSR 的表示拆分、对比学习，主要实验未直接列出 FedDCSR。研究原模型仍需与后续工作对照。
