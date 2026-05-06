# 实现 `main_lid_lrc.cu` 多GPU LID/LRC 计算计划

## 1) Summary

* 目标：根据 [main\_lid\_lrc.cu](file:///home/xuyifei/projects/bi_index/src/main_lid_lrc.cu#L1-L28) 注释，实现可运行的 `lid_lrc` 程序。

* 输入：`query`/`base` 二进制向量文件、多个 `k`、`dtype(float|uint8|int8)`、输出路径。

* 输出：每个 query 的 LID/LRC（float 二进制）+ 全局分布统计（均值、标准差、分位数、最值）打印。

* 约束：多GPU、显存受限分批、优先复用现有 CUDA/CUBLAS/CUB 能力，避免重复造轮子。

* 新增重点：`base_n` 最高可达 `1e9`，`dist_mean` 必须采用高精度累计策略。

* 新增重点：按你的要求，全流程使用 L2 平方距离，避免开根号开销。

## 2) Current State Analysis

* 当前 `lid_lrc` 已在构建中注册，但实现文件为空注释：

  * [src/CMakeLists.txt](file:///home/xuyifei/projects/bi_index/src/CMakeLists.txt#L27-L27)

  * [main\_lid\_lrc.cu](file:///home/xuyifei/projects/bi_index/src/main_lid_lrc.cu#L1-L28)

* 仓库已有可复用能力：

  * Bin 文件头与数据读取风格：`read_bin_header/load_query/BaseReaderRaw` 见 [main\_make\_gt.cu](file:///home/xuyifei/projects/bi_index/src/main_make_gt.cu#L46-L109)

  * 多GPU分批框架、设备上下文、GEMM 路径：见 [main\_make\_gt.cu](file:///home/xuyifei/projects/bi_index/src/main_make_gt.cu#L111-L238)、[main\_make\_gt.cu](file:///home/xuyifei/projects/bi_index/src/main_make_gt.cu#L460-L723)

  * Segmented sort + 设备端 TopK 合并：见 [main\_make\_gt.cu](file:///home/xuyifei/projects/bi_index/src/main_make_gt.cu#L359-L436)、[main\_make\_gt.cu](file:///home/xuyifei/projects/bi_index/src/main_make_gt.cu#L534-L699)

  * 分位数统计输出风格：见 [evaluator.h](file:///home/xuyifei/projects/bi_index/include/evaluator.h#L120-L156)

## 3) Proposed Changes

### 文件 1：`src/main_lid_lrc.cu`

实现完整程序，复用 `main_make_gt.cu` 的结构并按 LID/LRC 目标改造（距离统一使用 L2 平方）。

1. 命令行与参数解析

* 使用 `boost::program_options`，支持：

  * `--base`、`--query`、`--output`、`--dtype`

  * `--k`（逗号分隔，如 `1,10,100`）

  * `--gpus`（可选，空则自动使用全部可见 GPU）

  * `--batch_size`（base 分批大小）

  * `--n`、`--nq`（可选限量）

* 解析后统一校验：

  * `k` 全部 > 0；`max_k <= base_n`

  * `query/base` 维度一致

  * `dtype` 在允许集合内

1. I/O 与数据准备

* 读取 query 全量到 host（按 `dtype`）；base 通过 `BaseReaderRaw` 分批读取。

* 针对 `uint8/int8` 路径，在计算距离前统一转到更安全的累加类型（GPU 侧按 float/int32 计算），避免溢出。

1. 多GPU计算主流程（L2）

* 沿用“按 base 切分给多GPU + 逐批处理”的流程。

* 每个 GPU 持有：

  * query 常驻显存副本（row/col）

  * base 批缓冲区

  * 距离矩阵缓冲区

  * 每 query 的批内 TopK 临时结果（用于全局 `max_k` 合并）

  * 每 query 的高精度距离和（用于 `dist_mean`）

* 距离计算复用 GEMM 思路：

  * float：`cublasSgemm` 计算点积，再组合 `||q||^2 + ||b||^2 - 2 q·b`（直接得到 L2 平方）

  * int8/uint8：按现有安全路径（转 float 或 int32 计算）得到最终 float L2 平方距离用于指标计算

* 采用 CUB 分段排序抽取每 query 批内前 `max_k`，并与该 GPU 历史 TopK 归并。

* 每批同时累计该批所有距离的行和（每 query），最终得到每 query 全局 `dist_mean`。

* 精度策略（decision）：

  * 批内行和在 GPU 侧以 `double` 累加（避免长向量单批内误差放大）

  * 跨批与跨GPU在 CPU 侧以 `double` 继续累加，并使用补偿求和（Kahan/Neumaier）降低 `1e9` 规模累计误差

  * 最终 `dist_mean(q)` 计算为 `sum_dist_double(q) / base_n`

1. 跨GPU归并与指标计算

* 所有 GPU 批处理完成后，将各 GPU 的 TopK 回传 CPU，按 query 归并为全局前 `max_k` 距离（升序）。

* 合并各 GPU 的距离平方和，除以 `base_n` 得到 `dist2_mean(q)`。

* 对每个 query、每个 k 计算（均基于 L2 平方距离）：

  * `dist2_k = topk[k-1]`

  * `LRC = dist2_mean / dist2_k`

  * `LID = 2 / ( - (1/k) * sum_{i=1..k} log(dist2_i / dist2_k) )`（等价于原始 L2 定义但无需开根号）

* 数值稳定性：

  * 对 `dist2_i`、`dist2_k` 做下界裁剪 `eps`（如 `1e-20f`）

  * 对 `log` 输入比值做最小值裁剪，避免 `log(0)` 与除零

* 可选缩放技巧（decision）：

  * 增加可选参数 `--scale_factor`（默认 `1.0`，不缩放）

  * 若用户设置 `s`，则在计算前将 query/base 转为浮点后乘以 `s`，距离整体按 `s^2` 缩放

  * 因 LID/LRC 基于距离比值，理论上对一致缩放不敏感；该选项用于高精度实验与对比

1. 输出与统计

* 二进制输出格式（decision）：

  * `int32 nq`

  * `int32 nk`

  * `nk` 个 `int32 k值`

  * 紧随其后写入 `nq * nk` 个 `float lid`

  * 再写入 `nq * nk` 个 `float lrc`

* 控制台统计（按每个 k 分别输出）：

  * `mean/std/min/max/p5/p25/p50/p75/p95`

  * LID 与 LRC 各一组

* 分位数按排序后索引（含边界截断）实现，与仓库现有统计风格一致。

1. 资源与鲁棒性

* 完整释放 GPU 资源（stream/cublas/device buffers）。

* 对文件读取失败、参数非法、GPU 不可用等场景给出明确错误并返回非零码。

## 4) Assumptions & Decisions

* 决策 A：注释中的“多个 k”通过单参数 `--k 1,10,100` 输入，并在内部排序去重。

* 决策 B：输出路径虽示例为 `.txt`，但严格按注释要求写“二进制 float 文件”。

* 决策 C：LID/LRC 计算使用 L2 平方距离路径；LID 通过系数 2 与原始 L2 定义等价，不扩展 inner product 版本。

* 决策 D：为了显存与可扩展性，采用“query 常驻 + base 分批 + 多GPU并行 + 跨GPU CPU 归并”。

* 决策 E：`dist2_mean` 全链路使用双精度累计，并在 CPU 汇总阶段使用补偿求和。

* 决策 F：缩放技巧作为可选开关提供，默认关闭（`--scale_factor=1.0`）。

## 5) Verification Steps

1. 编译验证

* 执行仓库注释给出的构建命令，确认 `lid_lrc` 目标可编译通过。

1. 功能冒烟

* 选小数据（如 `test_data`）运行：

  * `dtype=float`

  * `dtype=uint8`

  * `dtype=int8`

* 检查程序正常结束、输出文件生成、统计指标完整打印。

1. 正确性抽样

* 使用 `--n` 截断 base（如 `1e4/1e5`）进行可控验证，确保实现先在小规模上正确。

* 对极小样本（可手算）比较：

  * `dist2_k`、`dist2_mean`

  * LID 与 LRC 是否与 L2 平方实现公式一致

* 重点检查 `k=1`、`k=max_k`、重复距离、零距离场景。

* 对比 `--scale_factor=1.0` 与其他缩放系数的结果一致性（允许浮点微小差异）。

1. 稳定性与边界

* 验证 `max_k > base_n`、维度不一致、非法 `dtype`、空 GPU 列表等错误路径。

* 验证多GPU与单GPU结果一致性（允许浮点微小误差）。
