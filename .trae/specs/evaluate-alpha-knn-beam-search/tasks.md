# Tasks
- [ ] Task 1: 新建评测脚本骨架与数据读取
  - [ ] SubTask 1.1: 在 `study_R` 新建 Python 脚本与命令行参数解析
  - [ ] SubTask 1.2: 实现 `base/query/groundtruth/knn` 的统一二进制读取
  - [ ] SubTask 1.3: 增加输入参数校验（`m/B/R/alpha` 与数据 shape）

- [ ] Task 2: 实现 alpha-KNN 图构建
  - [ ] SubTask 2.1: 依据 `knn_ids` 生成每点 `m` 出邻居
  - [ ] SubTask 2.2: 实现前 `int(alpha*m)` 最近邻 + 其余随机采样逻辑
  - [ ] SubTask 2.3: 保证无重复、无自环并输出图结构

- [ ] Task 3: 实现两种 Beam Search
  - [ ] SubTask 3.1: 实现标准 Beam Search（working/candidate 集合与标准终止条件）
  - [ ] SubTask 3.2: 明确定义 `exploration`（取最近 candidate -> 扩展邻居 -> 仅计算未计算过的距离）
  - [ ] SubTask 3.3: 实现改进 Beam Search（连续 `R` 次 exploration 最优距离未下降则早停，不按 visit 计数）
  - [ ] SubTask 3.4: 记录每个 query 的距离计算次数与最优距离下降次数

- [ ] Task 4: 实现评测统计与结果输出
  - [ ] SubTask 4.1: 计算每个算法的 `recall@1`
  - [ ] SubTask 4.2: 汇总均值与分布指标（至少包含均值、分位数）
  - [ ] SubTask 4.3: 输出下降次数分布与平均距离计算次数

- [ ] Task 5: 运行指定测试并验证
  - [ ] SubTask 5.1: 在单数据集、`alpha=0.7,1.0` 上执行试跑
  - [ ] SubTask 5.2: 校验脚本运行成功并保存结果文件
  - [ ] SubTask 5.3: 汇报测试结果并给出完整六数据集运行命令

# Task Dependencies
- Task 2 depends on Task 1
- Task 3 depends on Task 1 and Task 2
- Task 4 depends on Task 3
- Task 5 depends on Task 4
