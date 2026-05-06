- [x] 已新增脚本并支持命令行参数：`m`、`B`、`R`、`alpha` 列表、数据集路径
- [x] 已正确读取每个数据集的 `base/query/groundtruth/knn` 文件
- [x] 每个 alpha 都能构建一个 `m` 出度图，且满足无重复、无自环
- [x] 标准 Beam Search 已实现并可对全部 query 运行
- [x] 已清晰实现并使用 `exploration` 计数（非 visit 计数）
- [x] 改进 Beam Search 已实现并支持“连续 R 次 exploration 最优距离不下降”早停
- [x] 每个算法都输出 `recall@1` 均值与分布指标
- [x] 已输出“最优 visited 距离下降次数”分布统计
- [x] 已输出平均距离计算次数
- [x] 已在单数据集 + `alpha=0.7,1.0` 上测试通过并产出结果
- [x] 已提供完整六数据集运行方法（无需执行全量）

## 本次新增脚本
- `benchmark-python/study_R/evaluate_alpha_knn_beam_search.py`

## 单数据集测试命令（已执行）
```bash
python3 /home/xuyifei/projects/bi_index/benchmark-python/study_R/evaluate_alpha_knn_beam_search.py \
  --data_root /home/xuyifei/projects/bi_index/benchmark-python/study_R/data \
  --datasets sift1m \
  --m 32 --B 32 --R 8 \
  --alphas 0.7,1.0 \
  --entry_count 8 \
  --max_queries 200 \
  --output_json /home/xuyifei/projects/bi_index/benchmark-python/study_R/alpha_beam_result_sift1m_alpha0.7_1.0.json
```

## 单数据集测试结果（sift1m, 200 queries）
- 结果文件：`benchmark-python/study_R/alpha_beam_result_sift1m_alpha0.7_1.0.json`
- alpha=0.7
  - standard recall@1 mean: `0.7900`
  - improved recall@1 mean: `0.5450`
  - standard 平均距离计算次数: `829.135`
  - improved 平均距离计算次数: `452.420`
  - standard 平均最优visited下降次数: `9.030`
  - improved 平均最优visited下降次数: `8.435`
- alpha=1.0
  - standard recall@1 mean: `0.7800`
  - improved recall@1 mean: `0.5400`
  - standard 平均距离计算次数: `787.015`
  - improved 平均距离计算次数: `416.305`
  - standard 平均最优visited下降次数: `8.645`
  - improved 平均最优visited下降次数: `7.915`

## 六数据集运行命令（提供，不执行）
```bash
python3 /home/xuyifei/projects/bi_index/benchmark-python/study_R/evaluate_alpha_knn_beam_search.py \
  --data_root /home/xuyifei/projects/bi_index/benchmark-python/study_R/data \
  --datasets sift1m,deep1m,random1m_d64,random1m_d128,random1m_d256,random1m_d512 \
  --m 32 --B 32 --R 8 \
  --alphas 0.7,1.0 \
  --entry_count 8 \
  --output_json /home/xuyifei/projects/bi_index/benchmark-python/study_R/alpha_beam_result_all6_alpha0.7_1.0.json
```
