## 问题研判
- 结果仍不一致，且差异从第一个ID开始，说明 Top-100 排序整体偏离而非边界格式问题（文件头正确）。
- 高概率根因：
  1) 列布局转置实现（cublasLtMatrixTransform）与我们为 GEMM 设定的 `opA/opB` 不匹配，导致 `XY^T` 数值错误；
  2) GEMM 输出 `C` 的列主序访问仍可能有误差（跨批/跨GPU时混淆 row/col 索引）；
  3) 与参考的 tie-break 规则不同（相同距离时 ID 次序），应采用“按距离升序、距离相同按 ID 升序”。
  4) 多GPU合并逻辑虽然理论正确，但需要验证分批 + 合并在边界处未遗漏/重复；

## 修复方案
### 1. 去除 cublasLt 转置，改用显式 CUDA 转置核
- 目的：消除 `cublasLtMatrixTransform` 对内存布局描述不一致带来的不确定性。
- 实现：添加简洁的设备端转置核 `transposeKernel`（支持 `float/int8/uint8`），用于：
  - 将 `Q(nq,dim)` 行存储转置为 `Q_col(dim,nq)`；
  - 将每个子批 `Y(sub,dim)` 行存储转置为 `Y_col(dim,sub)`。
- 优点：转置语义明确、索引和步长可控，避免 Lt 的 layout 误用。

### 2. 固化 GEMM 参数与索引读取
- GEMM：统一使用 `cublasSgemm/cublasGemmEx(opA=T, opB=N, m=nq, n=sub, k=dim, lda=k, ldb=k, ldc=m)`。
- 读取：输出 `C` 按列主序访问，固定写法 `C[j * nq + q]`，并在复制前 `cudaStreamSynchronize`。
- 增加单元校验：随机抽样若干 `(q,j)`，用 CPU 直接算 `dot(x_q,y_j)`，与 GEMM 输出对比，出现偏差则日志提示具体 `q,j` 与数值。

### 3. L2 距离与内积统一排序语义
- L2：`dist = x2[q] + y2[j] − 2*dot`；
- 内积：`dist = −dot`；
- Top-100：维护 K 最小堆；最终输出按“距离升序、距离相同按 ID 升序”。

### 4. 多GPU与分批合并的健壮性检查
- 为每个 query 维护一个堆，遍历所有 GPU 与所有子批更新堆；
- 增加计数器统计每个 query 的候选计数，确保覆盖 `nbatch_total`；
- 加入断言：每个 query 最终堆大小恰为 K（若不足则报警）；

### 5. 只在新路径就地替换，不依赖项目内其他头
- 保持当前不引用 `common_utils.h`、`distance_utils.h`、`file_vector_reader.h`、`cuda_utils.cuh`、`kernels.cuh`；
- 基于 `std::ifstream` 实现基础读取与 pinned host 内存；

## 验证与回归
- 编译：`cmake --build cmake-build-release --target make_gt -j 30`。
- 运行：使用你提供的 sift1m 命令；新增校验日志：遇到数值偏差时给出样本位置与期望/实际值。
- 评估：`/home/xuyifei/projects/bi_index/test1.sh` 对比，差异应为 0；若仍有差异，打印 debug dump（首个 query 的前若干候选的 `(id,dist)`）。

## 变更范围
- 仅修改 `src/main_make_gt.cu`：
  - 增加转置核与 CPU/GPU比对函数；
  - 固化 GEMM 配置与索引读取；
  - 修正 Top-K tie-break；
  - 增加健壮性断言与调试日志（可在 release 下关闭）。

请确认后我将按上述方案实施修复并提交改动。