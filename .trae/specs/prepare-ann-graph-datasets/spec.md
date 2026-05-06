# Graph-Based ANN 数据准备与精确邻居计算 Spec

## Why
需要统一整理 6 个用于 graph-based ANN 的数据集，并补全缺失 groundtruth 与 base-base 精确邻居结果，为后续图索引构建与检索评测提供一致、可复用的数据输入。

## What Changes
- 在 `benchmark-python/study_R` 下实现数据整理脚本，将 6 个数据集统一落盘到 `data/<dataset_name>/`。
- 统一二进制格式：`[int32 n][int32 d][T*n*d]`，其中向量为 `float32`，ID 为 `int32`。
- 为 `deep1m` 计算并保存 query 对 base 的精确 `100-NN`（L2 平方距离）。
- 生成 4 个随机数据集（`d=64/128/256/512`，`nb=1e6`，`nq=1e4`），并计算 query groundtruth `100-NN`。
- 对每个数据集计算 base 内部精确 `100-NN`（排除自身），输出邻居 ID 与 L2 平方距离矩阵。
- 大规模向量计算采用 GPU，并支持充分利用 4 张 2080Ti。
- 先执行小规模数据正确性验证，再执行全量任务。

## Impact
- Affected specs: 数据集标准化、精确邻居离线计算、GPU 并行计算流程
- Affected code: `benchmark-python/study_R` 下的 Python 脚本与 `data/` 输出目录

## ADDED Requirements
### Requirement: 统一数据目录与格式
系统 SHALL 将 6 个数据集按统一目录与文件格式保存到当前工作目录下的 `data` 目录，每个数据集独立子目录。

#### Scenario: 数据集整理成功
- **WHEN** 用户执行数据整理入口脚本
- **THEN** 生成 `data/<dataset>/` 目录并包含 base/query/groundtruth 等标准文件
- **AND** 文件头为 `int32 n` 与 `int32 d`，数据体类型符合约定

### Requirement: Deep1M Groundtruth 补全
系统 SHALL 对 deep1m 数据集计算 query 对 base 的精确 `100-NN` 并保存结果文件。

#### Scenario: 缺失 groundtruth 自动补全
- **WHEN** 输入 deep1m base 与 query，且没有现成 groundtruth
- **THEN** 计算并输出 `100-NN` 的 `int32` 邻居 ID 与对应 `float32` L2 平方距离

### Requirement: 随机数据集生成与标注
系统 SHALL 生成 4 个随机 float32 数据集（维度 64/128/256/512），并为每个数据集计算 query 的精确 `100-NN`。

#### Scenario: 随机数据集生成成功
- **WHEN** 用户执行随机数据集生成流程
- **THEN** 为每个维度生成 `nb=1e6` 的 base 与 `nq=1e4` 的 query（各分量独立服从 `[0,1]` 均匀分布）
- **AND** 输出对应 query groundtruth 的邻居 ID 与 L2 平方距离

### Requirement: Base 内部精确邻居计算
系统 SHALL 为每个数据集的每个 base 向量计算 base 集合内精确 `100-NN`（排除自身）。

#### Scenario: base-base 结果输出
- **WHEN** 用户执行 base-base 精确邻居计算
- **THEN** 输出形状为 `n x 100` 的 `int32` 邻居 ID 矩阵
- **AND** 输出形状为 `n x 100` 的 `float32` L2 平方距离矩阵

### Requirement: GPU 加速与小规模验证
系统 SHALL 在大规模计算路径中使用 GPU，并在全量运行前完成小规模正确性验证。

#### Scenario: 先验验证后全量执行
- **WHEN** 用户启动完整流程
- **THEN** 先在小规模样本上对读取、写出与 `100-NN` 正确性做验证
- **AND** 验证通过后再进入全量数据处理

## MODIFIED Requirements
### Requirement: 无
本次变更不修改既有需求，新增独立能力。

## REMOVED Requirements
### Requirement: 无
**Reason**: 无历史需求被移除。  
**Migration**: 无。
