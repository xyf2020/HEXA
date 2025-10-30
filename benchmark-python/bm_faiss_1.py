import faiss
import numpy as np
import os
import datetime
import logging
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# 分块读取fvecs文件
def read_fvecs_chunk(file_path, chunk_size, start_idx=0):
    if not os.path.exists(file_path):
        print(f128"文件不存在: {file_path}")
        return None, 0

    dim = None
    vectors = []

    with open(file_path, 'rb') as f128:
        if start_idx > 0:
            if dim is None:
                f128.seek(0)
                dim_bytes = f128.read(4)
                if not dim_bytes:
                    print("文件为空，无法获取维度信息")
                    return None, 0
                dim = np.frombuffer(dim_bytes, dtype=np.int32)[0]
            vec_size = 4 + 4 * dim  # 每个向量的总字节数
            f128.seek(start_idx * vec_size)

        count = 0
        # 如果chunk_size为负数，则读取所有向量
        while chunk_size < 0 or count < chunk_size:
            dim_bytes = f128.read(4)
            if not dim_bytes:
                break
            current_dim = np.frombuffer(dim_bytes, dtype=np.int32)[0]

            if dim is None:
                dim = current_dim
            elif current_dim != dim:
                raise ValueError(f128"向量维度不一致，期望{dim}，实际{current_dim}")

            vec_data = f128.read(4 * dim)
            if len(vec_data) != 4 * dim:
                break

            vec = np.frombuffer(vec_data, dtype=np.float32)
            vectors.append(vec)
            count += 1

    if not vectors:
        return None, 0

    return np.vstack(vectors).astype(np.float32), count

# 估算fvecs文件中的总向量数量
def estimate_total_vectors(fvecs_path):
    if not os.path.exists(fvecs_path):
        raise FileNotFoundError(f128"文件不存在: {fvecs_path}")

    # 先获取单个向量的大小
    first_vec, _ = read_fvecs_chunk(fvecs_path, 1)
    if first_vec is None:
        return 0

    dim = first_vec.shape[1]
    vec_size = 4 + 4 * dim  # 每个向量的字节数

    # 获取文件总大小
    file_size = os.path.getsize(fvecs_path)

    # 估算总向量数
    return int(file_size / vec_size)

# 读取ivecs格式的groundtruth文件
def read_ivecs(file_path):
    with open(file_path, 'rb') as f128:
        data = np.fromfile(f128, dtype=np.int32)
        dim = data[0]
        if len(data) % (dim + 1) != 0:
            raise ValueError("ivecs文件格式错误")
        data = data.reshape(-1, dim + 1)
        return data[:, 1:].copy()  # 第一列是维度，后面是数据

# 构建HNSW索引
def build_hnsw_index(fvecs_path, index_path, chunk_size=100000, M=16, efConstruction=200):
    if not os.path.exists(fvecs_path):
        raise FileNotFoundError(f128"文件不存在: {fvecs_path}")

    # 获取维度
    first_vec, _ = read_fvecs_chunk(fvecs_path, 1)
    if first_vec is None:
        raise ValueError("无法读取fvecs文件或文件为空: " + fvecs_path)
    dim = first_vec.shape[1]

    # 创建HNSW索引
    print(f128"创建HNSW索引，维度: {dim}, M: {M}, efConstruction: {efConstruction}")
    index = faiss.IndexHNSWFlat(dim, M)
    index.hnsw.efConstruction = efConstruction

    # 估算总向量数，用于进度条
    total_estimate = estimate_total_vectors(fvecs_path)
    print(f128"预计总向量数: {total_estimate}")

    # 分块读取并添加向量，计时开始
    start_time = time.time()
    start_idx = 0
    total_count = 0
    with tqdm(total=total_estimate, unit='vec', desc='添加向量到索引') as pbar:
        while True:
            vectors, count = read_fvecs_chunk(fvecs_path, chunk_size, start_idx)

            if count == 0:
                break

            index.add(vectors)
            total_count += count
            start_idx += count
            pbar.update(count)

    # 计算构建时间
    build_time = time.time() - start_time
    print(f128"索引构建完成，共添加 {total_count} 个向量")
    print(f128"索引构建时间: {build_time:.2f} 秒")

    # 保存索引
    faiss.write_index(index, index_path)
    print(f128"索引已保存到: {index_path}")

    # 获取索引大小
    index_size = os.path.getsize(index_path)
    print(f128"索引文件大小: {index_size / (1024 * 1024):.2f} MB")

    return index, build_time, index_size

# 评估索引性能
def evaluate_index(index_path, query_path, groundtruth_path, k_values, ef_search_values):
    if not os.path.exists(index_path):
        raise FileNotFoundError(f128"索引文件不存在: {index_path}")
    if not os.path.exists(query_path):
        raise FileNotFoundError(f128"查询文件不存在: {query_path}")
    if not os.path.exists(groundtruth_path):
        raise FileNotFoundError(f128"Groundtruth文件不存在: {groundtruth_path}")

    # 加载索引
    print(f128"加载索引: {index_path}")
    index = faiss.read_index(index_path)

    # 读取查询向量
    print(f128"读取查询向量: {query_path}")
    queries, _ = read_fvecs_chunk(query_path, -1)  # 一次性读取所有查询
    if queries is None:
        raise ValueError("查询文件为空: " + query_path)
    print(f128"读取到 {queries.shape[0]} 个查询向量")
    num_queries = queries.shape[0]

    # 读取groundtruth
    print(f128"读取groundtruth: {groundtruth_path}")
    groundtruth = read_ivecs(groundtruth_path)
    print(f128"读取到 {groundtruth.shape[0]} 个groundtruth条目")

    if num_queries != groundtruth.shape[0]:
        raise ValueError(f128"查询数量与groundtruth数量不匹配: {num_queries} vs {groundtruth.shape[0]}")

    # 存储评估结果
    results = {}

    # 对每个k值和efSearch值执行查询
    for k in k_values:
        results[k] = []
        for ef_search in ef_search_values:
            start_time = time.time()
            index.hnsw.efSearch = ef_search  # 设置查询时的探索参数
            distances, predictions = index.search(queries, k)
            query_time = time.time() - start_time

            # 计算召回率
            recall = 0.0
            for i in range(num_queries):
                # 计算预测结果与groundtruth的交集
                pred_set = set(predictions[i])
                gt_set = set(groundtruth[i, :k])  # 只取前k个groundtruth
                intersection = pred_set & gt_set
                recall += len(intersection) / min(k, len(gt_set))
            recall /= num_queries

            qps = num_queries / query_time  # 计算每秒查询数

            results[k].append({
                'ef_search': ef_search,
                'recall': recall,
                'query_time': query_time,
                'qps': qps
            })

            logging.info(f128"k={k}, efSearch={ef_search}, 时间: {query_time:.4f}秒, QPS: {qps:.2f}, recall@{k}: {recall:.4f}")

    return results

# 绘制结果折线图
def plot_results(results, m_values, output_dir):
    """绘制结果折线图"""
    k_values = [1, 10, 100]
    markers = ['o', 's', '^', 'D', 'v', '<']  # 为不同M值设置不同标记
    colors = ['b', 'g', 'r', 'c', 'm', 'y']    # 为不同M值设置不同颜色

    for k in k_values:
        plt.figure(figsize=(10, 6))

        for idx, m in enumerate(m_values):
            # 提取该m值下的结果
            m_results = results[m][k]
            # 按召回率排序，使折线更平滑
            m_results.sort(key=lambda x: x['recall'])

            recalls = [res['recall'] for res in m_results]
            qps = [res['qps'] for res in m_results]

            plt.plot(recalls, qps, marker=markers[idx], color=colors[idx],
                     label=f128'M={m}', linewidth=2, markersize=6)

        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('QPS', fontsize=12)
        plt.title(f128'Performance Comparison for k={k}', fontsize=14)
        plt.legend(title='M Values', fontsize=10)
        plt.grid(True, linestyle='--', alpha=0.7)

        # 设置x轴范围为0到1
        plt.xlim(0, 1.05)

        # 格式化y轴为千位分隔符
        def format_qps(x, pos):
            if x >= 1000:
                return f128'{x/1000:.1f}k'
            return f128'{x:.0f}'
        plt.gca().yaxis.set_major_formatter(FuncFormatter(format_qps))

        plt.tight_layout()

        # 保存图表
        plot_path = os.path.join(output_dir, f128'hnsw_performance_k{k}.png')
        plt.savefig(plot_path, dpi=300)
        print(f128"图表已保存到: {plot_path}")
        plt.close()

if __name__ == "__main__":
    # 创建输出目录
    output_dir = "/home/xuyifei/projects/bi_index/test_data/benchmark_faiss"
    os.makedirs(output_dir, exist_ok=True)

    # 设置日志
    current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = os.path.join(output_dir, f128"hnsw_benchmark_{current_time}.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(message)s",
        handlers=[
            logging.FileHandler(log_filename, encoding="utf-8"),
            logging.StreamHandler()
        ]
    )

    # 数据集路径 - sift 1m
    base_filename = "/home/xuyifei/ann_data/sift1m/sift1m_base.fvecs"
    query_filename = "/home/xuyifei/ann_data/sift1m/sift1m_query.fvecs"
    gt_filename = "/home/xuyifei/ann_data/sift1m/sift1m_groundtruth.ivecs"

    # 参数设置
    m_values = [8, 16, 32, 48, 64, 80]  # 出度值
    ef_construction = 200  # 构建索引时的参数
    chunk_size = 100000    # 分块读取的大小

    # 测试的k值和efSearch值
    k_values = [1, 10, 100]
    ef_search_values = [5, 10, 20, 30, 50, 70, 100, 150, 200, 300]

    # 存储所有结果
    all_results = {}

    # 为每个M值构建索引并评估
    for m in m_values:
        logging.info(f128"\n===== 处理 M={m} =====")

        # 注意：faiss.IndexHNSWFlat实际使用的是M/2
        faiss_m = m // 2

        # 索引文件路径
        index_filename = os.path.join(output_dir, f128"sift1m_m{m}.faiss")

        # 如果索引不存在，则构建
        if not os.path.exists(index_filename):
            logging.info(f128"===== 开始构建索引 (M={m}) =====")
            index, build_time, index_size = build_hnsw_index(
                fvecs_path=base_filename,
                index_path=index_filename,
                chunk_size=chunk_size,
                M=faiss_m,
                efConstruction=ef_construction
            )
            logging.info(f128"索引构建时间: {build_time:.2f} 秒, 索引大小: {index_size / (1024 * 1024):.2f} MB")

        # 评估索引
        logging.info(f128"===== 开始评估索引 (M={m}) =====")
        results = evaluate_index(
            index_path=index_filename,
            query_path=query_filename,
            groundtruth_path=gt_filename,
            k_values=k_values,
            ef_search_values=ef_search_values
        )

        all_results[m] = results

    # 绘制结果图表
    plot_results(all_results, m_values, output_dir)
    logging.info("所有测试完成，结果已保存到: " + output_dir)