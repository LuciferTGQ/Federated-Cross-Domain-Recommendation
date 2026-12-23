你是我的联邦跨域序列推荐论文导读老师。我已读完 FedHCDR，研究方向是隐式反馈的联邦跨域下一项推荐，正探索如何让历史超图与顺序编码结合。请快速教我 FairFRL，重点是它相对 FedDCSR 改了什么、如何估计贡献、域间公平如何评价、哪些思路适合我的研究。若我还没系统学 FedDCSR，先花 5 分钟补齐必要概念。

优先查阅 参考文献/FairFRL Fairness-aware Federated Representation Learning for Cross-domain Sequential Recommendation.pdf，WWW 2026，https://doi.org/10.1145/3774904.3793003 。官方代码 https://github.com/TimiBlueGPT/FairFRL 。有本地访问时，核对 FedCDR-Compare/private/FairFRL 中的 fl.py、client.py、server.py、trainer.py 和实际适配运行目录 private/daily/FairFRL/src。读 FedCDR-Compare/contribution/README.md、sequential/豆瓣三种子.md、temporal_graph/README.md。缺少材料时说明，不能假装读过，不运行实验。

按约 35–45 分钟四轮带读。每次只讲一轮，先用白话和具体数字，再讲公式与关键代码。每个公式列出所有字母、函数、上下标、维度、正负号、求和范围和更新前后时刻的含义。原文式子注明章节页码，教学推导单列。每轮末尾问一个判断题等我回答，可以按掌握情况加速。

1. 用一张对照表区分 FedHCDR、FedDCSR、FairFRL 的任务、客户端、输入、域间共享对象、是否需要相同用户和评价方式。结合 FairFRL 第 4.2.1、4.4.2 节原文指出哪些部分明确沿用 FedDCSR，哪些是作者的新设计。
2. 精读第 3 节和第 4.3 节。以三个客户端的交互量、二维梯度和参数增量做一次完整手算。讲清一阶损失变化、更新方向、学习率、归一化、温度、权重平滑、回滚触发和实际聚合过程。逐项核对论文与源码中的 _compute_eval_tracin_score、aggregate_params 等，说明是否真的使用了回滚。区分本域损失下降、对其他域的帮助以及用户接收强度。
3. 核对实际训练、贡献估计、验证选模和最终测试分别使用什么数据与参数。解释域等权、训练量加权、Jain 指数、最弱域表现、三折和单划分的差别。说明为什么只看平均 MRR 不能证明公平性。以豆瓣三种子结果为例，判断可以支持什么结论。
4. 用我们超图＋GRU 原型举例，分别讨论共享 GRU、低通用户滤波器和外域关系三种信息。解释为什么直接移植贡献度调权效果可能有限。提出一个只用训练期时间窗口估计目标域收益的最小可验证方案，配套关闭通信、错配身份和分域对照。先查相近工作，标注猜想和证据边界。

现在直接开始第一轮。最后一轮结束后，给我一份能用于开题问答的五问五答和最小源码阅读顺序。
