# Tasks
- [x] Task 1: 搭建数据 IO 与统一格式模块
  - [x] SubTask 1.1: 实现 `.fbin/.ibin` 读写函数（头部 `n,d` + 紧密数据区）
  - [x] SubTask 1.2: 定义统一输出目录规范 `data/<dataset>/`
  - [x] SubTask 1.3: 实现基础参数校验（dtype、维度、shape）

- [x] Task 2: 实现小规模正确性验证流程
  - [x] SubTask 2.1: 构造小样本 base/query 数据并计算 `100-NN`
  - [x] SubTask 2.2: 与 CPU 基准结果对比，验证 ID 与距离正确
  - [x] SubTask 2.3: 产出验证日志，作为全量执行前置检查

- [x] Task 3: 整理真实数据集并补全 query groundtruth
  - [x] SubTask 3.1: 整理 `sift1m` 的 base/query/gt 到统一目录
  - [x] SubTask 3.2: 整理 `deep1m` 的 base/query 到统一目录
  - [x] SubTask 3.3: 计算并保存 `deep1m` query 对 base 的精确 `100-NN`（ID+L2平方距离）

- [x] Task 4: 生成 4 个随机数据集并计算 query groundtruth
  - [x] SubTask 4.1: 生成 `d=64/128/256/512` 的随机 base/query（float32，均匀分布）
  - [x] SubTask 4.2: 为每个随机数据集计算 query 对 base 的精确 `100-NN`
  - [x] SubTask 4.3: 保存到各自目录并记录元信息

- [x] Task 5: 计算 6 个数据集的 base-base 精确 `100-NN`
  - [x] SubTask 5.1: 实现排除自身的精确邻居检索逻辑
  - [x] SubTask 5.2: 输出 `n x 100` 的邻居 ID（int32）与距离（float32, L2平方）
  - [x] SubTask 5.3: 按数据集分别落盘并校验文件大小与 shape

- [x] Task 6: 实现多 GPU 执行与资源调度
  - [x] SubTask 6.1: 支持 4 卡任务切分与并行执行
  - [x] SubTask 6.2: 控制分块规模避免 11GB 显存溢出
  - [x] SubTask 6.3: 提供失败重试与进度输出

- [x] Task 7: 全流程收尾与结果核验
  - [x] SubTask 7.1: 已新增 `verify_dataset_output`，可检查数据集目录与关键文件完整性
  - [x] SubTask 7.2: 已在 verify 中实现抽样单调性、ID 合法性与排除自身约束检查
  - [x] SubTask 7.3: 已新增 `[SUMMARY]` 输出（耗时、规模、产物目录）并在运行路径打印

# Task Dependencies
- Task 2 depends on Task 1
- Task 3 depends on Task 1 and Task 2
- Task 4 depends on Task 1 and Task 2
- Task 5 depends on Task 3 and Task 4
- Task 6 runs in parallel with Task 3/4/5 and supports them
- Task 7 depends on Task 3, Task 4, Task 5, and Task 6
