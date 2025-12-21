## 输入与数据格式

* 使用 `memmap` 读取 `baseFilename` 与 `queryFilename`：头部 `uint32 n` + `int32 dim`，数据偏移 `8`，形状 `(n, dim)`，按 `vec_type` 选择 `float32`、`uint8` 或 `int8`（参考 `benchmark-python/verify.py:16-25`）。

* 读取 `gtFilename`：头部 `int32 nq` + `int32 k`，后续为 `int32[nq*k]` 的 ID，reshape 为 `(nq, k)`（参考 `benchmark-python/gt.py:11-16`）。

## 计算逻辑（仅按需读取）

* 对每个查询 i 的前 K 个邻居 ID，使用 `memmap` 切片按需读取 `base[ids]`，不对 base 全量预计算或加载。

* `dist_type="l2"`：

  * `vec_type=float`：取 `x = base[ids].astype(float32)`，`q = query[i].astype(float32)`，计算 `d = x - q`，`dist = np.einsum('ij,ij->i', d, d)`。

  * `vec_type=uint8/int8`：同样取 `x, q` 转为 `int32` 后执行上式，得到整数距离。

* `dist_type="inner_product"`：

  * `vec_type=float`：`dist = x @ q`（`float32`）。

  * `vec_type=uint8/int8`：`dist = x.astype(int32) @ q.astype(int32)`（`int32`）。

* 按 `gt` 中原有顺序计算并写出，不做重新排序。

## 写出格式

* 写入到 `gtDistFilename`：

  * 写 `int32 nq`、`int32 k`；

  * 写 `int32[nq*k]` 的 ID（按行展平）；

  * 写距离数组：`float32[nq*k]` 当 `vec_type=float`，或 `int32[nq*k]` 当 `vec_type=uint8/int8`。

## 异常校验

* 校验 `dim(base) == dim(query)`、`nq == gt.shape[0]`；

* 校验 `ids` 均在 `[0, nb)` 范围；

* 越界或不匹配抛出 `ValueError`。

## 性能策略

* 全程使用 `memmap` 并仅对需要的 `ids` 进行切片读取；

* 每次只处理一个查询的 K 个邻居，避免对 base 的全量访问；

* 距离计算使用向量化批处理，避免逐元素循环。

## 程序结构

* 在 `gt_to_gt_with_dist.py` 内实现：`read_header`、`memmap_vectors`、`read_gt_ids`、`write_gt_with_dists`、`main()`；

* `main()` 使用已有 4 个路径变量与 `dist_type`、`vec_type` 驱动流程，`__main__` 入口直接执行；

* 执行后打印 `nq`、`k`、数据类型与输出文件路径以便验证。

## 参考实现位置

* `benchmark-python/verify.py:16-25`（头部与 memmap）

* `benchmark-python/gt.py:11-16`（groundtruth 读取）

