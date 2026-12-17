# 商城三域时序验证

[REES46 数据发布页](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store) · [划分统计](data.json) · [实测与区间](商城逐域实测.md) · [豆瓣对照](../sequential/豆瓣逐域实测.md)

- 2019 年 10 月，电子产品、家电、电脑各作一个客户端。浏览、加购、购买均算正例，只取用户首次接触每件商品的时间，同秒多件随机保留一件。任务是预测下一件新接触商品，不能解释为预测购买。
- UTC 1–21 日训练，22–26 日验证，27–31 日测试。各域训练期至少 8 次不同秒交互，以统一的用户哈希顺序各抽至多 8192 人，保留最近 16 项，迭代筛到物品至少 5 人、用户至少 4 项。最终 23438 名用户，仅 35 人三域重叠，不要求用户对齐。域间不共享原始序列。
- 验证、测试各取该时段首件新商品，训练目录外的目标跳过，测试有 388 个此类目标。测试历史可包含此前的验证期行为。每个目标固定配 999 个无重复负例，排除用户当月全部已知商品，完整月历史仅用于负例排除。与静态随机留出实验不能横比。
- 沿用[豆瓣的实现和选模规则](../sequential/数据与运行.md)，包括 FairFRL 的验证集参与贡献估计和混合权重测试。LocalDCSR 只保留共同初始化，后续无通信。ItemCosine 按训练集二值交互列余弦与历史逐项相加，平分按固定随机序打破。每个方法只跑 seed 42。

在本分支根目录、全新运行目录中复用同级 FedHCDR-Retail/private/retail-oct.zip 和 retail_source.json，并按豆瓣说明准备上游仓库。原始记录、评价候选与权重留在 private 下。

```text
python seq_shop_raw.py
python seq_shop_data.py
python seq_douban.py --shop FedDCSR FedContrastVAE FedSASRec LocalDCSR LocalSASRec FairFRL
python -X utf8 seq_daily_results.py --shop
```

## 选型依据

同一行按域等权 MRR（%），只比较行内方法，横线表示未跑。同一来源的静态推荐结果不能与时序任务直接相减。

|时序场景|FedSASRec|FedContrastVAE|LocalDCSR|FedDCSR|FairFRL|
|---|---:|---:|---:|---:|---:|
|[Amazon FKCB](../复现选型实测.md)|10.477|11.615|—|15.194|14.908|
|[豆瓣](../sequential/豆瓣逐域实测.md)|4.610|5.606|5.958|5.978|6.016|
|[商城](商城逐域实测.md)|8.448|10.716|11.814|12.212|11.598|

FedDCSR 在三个来源的 MRR 都领先所测两种论文联邦对照。豆瓣 HR@10 低于 FedContrastVAE，NDCG@10 基本持平。商城相对 LocalDCSR 的 MRR 差为 +0.398 个百分点，95% 用户配对区间 [+0.124, +0.672]，家电域回落 0.067 个百分点，整体仍低于本域 ItemCosine 的 14.767%。豆瓣与 LocalDCSR 相差 +0.020，区间覆盖零。优先研究 FedDCSR 时，应保留本地模型和商品共现对照，用多种子检验协作收益。
