# Alpha-KNN图构建与Beam Search评测 Spec

## Why
需要基于现有六个数据集的 `knn` 结果构造不同随机性强度（alpha）的图，并比较标准与改进 Beam Search 的检索表现与计算代价，为后续图搜索策略选择提供依据。

## What Changes
- 新增一个 Python 脚本，通过命令行参数读取数据与超参数 `m`、`B`、`R`、`alpha` 列表。
- 基于每个数据集的 `knn_ids`/`knn_dists` 构建多个 `m` 出度图（每个 alpha 一个图）。
- 图构建规则：前 `int(alpha*m)` 个邻居取最近点，剩余邻居从其余候选随机采样；保证无重复、无自环。
- 在每个图上运行两种 Beam Search（标准版、带“连续 R 次 exploration 最优 visited 距离不下降”早停版）。
- 对全部 query 统计并输出：`recall@1`、分布指标（均值等）、最优 visited 距离下降次数分布、平均距离计算次数。
- 先在单数据集上使用 `alpha=0.7,1.0` 进行测试与结果汇报；提供完整运行命令但不执行全量。

## Impact
- Affected specs: 图构建策略、图搜索评测流程、统计输出规范
- Affected code: `benchmark-python/study_R` 下新增评测脚本与结果输出文件

## ADDED Requirements
### Requirement: Alpha 控制的 KNN 图构建
系统 SHALL 支持根据 `m` 与 alpha 列表从 `knn` 文件构建多个有向图。

#### Scenario: 单个 alpha 图构建成功
- **WHEN** 用户输入某数据集、`m` 与单个 alpha
- **THEN** 每个点生成恰好 `m` 个出邻居
- **AND** 邻居集合无重复、无自环
- **AND** 前 `int(alpha*m)` 个来自最近邻，其余来自剩余候选随机采样

### Requirement: 两种 Beam Search 检索
系统 SHALL 在每个 alpha 图上执行两种 Beam Search 并输出对比结果。

#### Scenario: 标准 Beam Search 执行
- **WHEN** 对某 query 执行标准 Beam Search
- **THEN** 使用 `working set` 与大小为 `B` 的 `candidate set`
- **AND** 满足标准终止条件时停止

#### Scenario: 改进 Beam Search 执行
- **WHEN** 对某 query 执行改进 Beam Search
- **THEN** 除标准终止条件外，维护“visited 过的点到 query 的当前最小距离”
- **AND** `exploration` 被定义为：从 `candidate set` 取出当前最近点，访问其邻居，并仅对未计算过距离的邻居执行距离计算
- **AND** 每次完成一次上述 `exploration` 后，检查当前最小距离是否下降
- **AND** 若该最小距离连续 `R` 次 exploration 未下降则早停（注意不是按 visit 次数计数）
- **AND** 任一终止条件满足即停止

### Requirement: 评测指标输出
系统 SHALL 输出每个数据集、每个 alpha、每种算法的统计结果。

#### Scenario: 指标统计成功
- **WHEN** 检索全部 query 完成
- **THEN** 输出 `recall@1` 的均值与分布指标
- **AND** 输出“visited 最优距离下降次数”分布
- **AND** 输出平均距离计算次数

### Requirement: 小范围试跑与复现指引
系统 SHALL 支持先做小范围测试并汇报。

#### Scenario: 指定测试组合运行
- **WHEN** 用户指定一个数据集与 `alpha=0.7,1.0`
- **THEN** 仅执行该测试组合并产出结果
- **AND** 同时提供完整六数据集运行命令说明

## MODIFIED Requirements
### Requirement: 无
本次为新增评测能力，不修改既有数据准备需求。

## REMOVED Requirements
### Requirement: 无
**Reason**: 无需移除历史能力。  
**Migration**: 无。
