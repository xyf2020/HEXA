import faiss
import numpy as np
import os
import datetime
import logging
import sys
import time
from tqdm import tqdm
from memory_profiler import profile
import argparse

# 全局测量索引构建和查询的峰值内存

def read_fvecs_chunk(file_path, chunk_size, start_idx=0):
    """分块读取fvecs文件"""
    if not os.path.exists(file_path):
        print(f"文件不存在: {file_path}")
        return None, 0

    file_size = os.path.getsize(file_path)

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
                print(f"读取到文件末尾，共读取 {count} 个向量")
                break
            current_dim = np.frombuffer(dim_bytes, dtype=np.int32)[0]

            if dim is None:
                dim = current_dim
                print(f"检测到向量维度: {dim}")
            elif current_dim != dim:
                raise ValueError(f"向量维度不一致，期望{dim}，实际{current_dim}")

            vec_data = f128.read(4 * dim)
            if len(vec_data) != 4 * dim:
                print(f"读取到不完整的向量数据，预期 {4*dim} 字节，实际 {len(vec_data)} 字节")
                break

            vec = np.frombuffer(vec_data, dtype=np.float32)
            vectors.append(vec)
            count += 1

    if not vectors:
        print(f"未读取到任何向量，文件可能为空或格式错误")
        return None, 0

    return np.vstack(vectors).astype(np.float32), count

def estimate_total_vectors(fvecs_path):
    """估算fvecs文件中的总向量数量，用于进度条"""
    if not os.path.exists(fvecs_path):
        raise FileNotFoundError(f"文件不存在: {fvecs_path}")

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

def read_ivecs(file_path):
    """读取ivecs格式的groundtruth文件"""
    with open(file_path, 'rb') as f:
        data = np.fromfile(f, dtype=np.int32)
        dim = data[0]
        if len(data) % (dim + 1) != 0:
            raise ValueError("ivecs文件格式错误")
        data = data.reshape(-1, dim + 1)
        return data[:, 1:].copy()  # 第一列是维度，后面是数据

# @profile(precision=4)
def build_hnsw_index(fvecs_path, index_path, chunk_size=100000, M=16, efConstruction=200):
    """构建HNSW索引并返回构建时间，带内存分析"""
    if not os.path.exists(fvecs_path):
        raise FileNotFoundError(f"文件不存在: {fvecs_path}")

    # 获取维度
    first_vec, _ = read_fvecs_chunk(fvecs_path, 1)
    if first_vec is None:
        raise ValueError("无法读取fvecs文件或文件为空"+fvecs_path)
    dim = first_vec.shape[1]

    # 创建HNSW索引
    print(f"创建HNSW索引，维度: {dim}, M: {M}, efConstruction: {efConstruction}")
    index = faiss.IndexHNSWFlat(dim, M)
    index.hnsw.efConstruction = efConstruction

    # 估算总向量数，用于进度条
    total_estimate = estimate_total_vectors(fvecs_path)
    print(f"预计总向量数: {total_estimate}")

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
    print(f"索引构建完成，共添加 {total_count} 个向量")
    print(f"索引构建时间: {build_time:.2f} 秒")

    # 保存索引
    faiss.write_index(index, index_path)
    print(f"索引已保存到: {index_path}")

    # 获取索引大小
    index_size = os.path.getsize(index_path)
    print(f"索引文件大小: {index_size / (1024 * 1024):.2f} MB")

    return index, build_time, index_size

# k_efSearch_list = [(k, efSearch), ]
def evaluate_index(index_path, query_path, groundtruth_path, k_efSearch_list):
    """评估索引性能，带内存分析"""
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"索引文件不存在: {index_path}")
    if not os.path.exists(query_path):
        raise FileNotFoundError(f"查询文件不存在: {query_path}")
    if not os.path.exists(groundtruth_path):
        raise FileNotFoundError(f"Groundtruth文件不存在: {groundtruth_path}")

    # 加载索引
    print(f"加载索引: {index_path}")
    index = faiss.read_index(index_path)

    # 读取查询向量
    print(f"读取查询向量: {query_path}")
    queries, _ = read_fvecs_chunk(query_path, -1)  # 一次性读取所有查询
    if queries is None:
        raise ValueError("查询文件为空"+query_path)
    print(f"读取到 {queries.shape[0]} 个查询向量")

    # 读取groundtruth
    print(f"读取groundtruth: {groundtruth_path}")
    groundtruth = read_ivecs(groundtruth_path)
    print(f"读取到 {groundtruth.shape[0]} 个groundtruth条目")

    if queries.shape[0] != groundtruth.shape[0]:
        raise ValueError(f"查询数量与groundtruth数量不匹配: {queries.shape[0]} vs {groundtruth.shape[0]}")

    # 执行查询并计时
    for idx, (k,efSearch) in enumerate([(1,1),]+k_efSearch_list):
        start_time = time.time()
        index.hnsw.efSearch = efSearch  # 设置查询时的探索参数
        distances, predictions = index.search(queries, k)
        query_time = time.time() - start_time

        # 计算召回率
        recall = 0.0
        for i in range(queries.shape[0]):
            # 计算预测结果与groundtruth的交集
            pred_set = set(predictions[i])
            gt_set = set(groundtruth[i, :k])  # 只取前k个groundtruth
            intersection = pred_set & gt_set
            recall += len(intersection) / min(k, len(gt_set))
        recall /= queries.shape[0]
        if idx>0:
            logging.info(f"({idx}), k={k}, efSearch={efSearch}, time: {query_time:.4f} sec, QPS: {queries.shape[0] / query_time:.2f}, recall@{k}: {recall:.4f}")


current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
log_filename = f"/home/xuyifei/projects/bi_index/test_data/benchmark_faiss/{current_time}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(message)s",  # 日志内容格式（含时间戳）
    handlers=[
        logging.FileHandler(log_filename, encoding="utf-8"),  # 写入带时间戳的文件
        logging.StreamHandler()  # 输出到控制台
    ]
)

if __name__ == "__main__":
    m = 64
    efConstruction=200
    # base_filename="/home/xuyifei/ann_data/sift1m/sift1m_base.fvecs"
    # index_filename=f"/home/xuyifei/projects/bi_index/test_data/benchmark_faiss/sift1m_m{m}.faiss"
    # query_filename="/home/xuyifei/ann_data/sift1m/sift1m_query.fvecs"
    # gt_filename="/home/xuyifei/ann_data/sift1m/sift1m_groundtruth.ivecs"

    # base_filename = "/home/xuyifei/ann_data/sift100m/base.fvecs"
    # index_filename = f"/home/xuyifei/projects/bi_index/test_data/benchmark_faiss/sift100m_m{m}.faiss"
    # query_filename = "/home/xuyifei/ann_data/sift100m/query.fvecs"
    # gt_filename = "/home/xuyifei/ann_data/sift100m/groundtruth.ivecs"

    base_filename="/data1/xuyifei/ann_data/spacev1b/spacev1b_base.i8bin"
    query_filename="/data1/xuyifei/ann_data/spacev1b/query.i8bin"
    gt_filename="/data1/xuyifei/ann_data/spacev1b/query.i8bin"
    index_filename = f"/home/xuyifei/projects/bi_index/test_data/benchmark_faiss/spacev1b_m{m}.faiss"

    print("===== 开始构建索引 (测量峰值内存) =====")
    index, build_time, index_size = build_hnsw_index(
        fvecs_path=base_filename,
        index_path=index_filename,
        chunk_size=10000,
        M=int(m/2),
        efConstruction=efConstruction
    )
    k_efSearch_list = [(1,1),(1,2),(1,3),(1,5),(1,10),(1,20),(10,5),(10,10),(10,30),(10,50), (10,70),(10,100),(100,30),(100,50), (100,100),(100,150),(100,200),(100,300),(100,400)]
    print("\n===== 开始查询测试 =====")
    evaluate_index(
        index_path=index_filename,
        query_path=query_filename,
        groundtruth_path=gt_filename,
        k_efSearch_list=k_efSearch_list
    )

# 检测到向量维度: 128
# 创建HNSW索引，维度: 128, M: 32, efConstruction: 200
# 检测到向量维度: 128
# 预计总向量数: 100000000
# 添加向量到索引:   0% 0/100000000 [00:00<?, ?vec/s]检测到向量维度: 128
# 添加向量到索引: 100% 100000000/100000000 [7:52:27<00:00, 2515.78vec/s]读取到文件末尾，共读取 0 个向量
# 未读取到任何向量，文件可能为空或格式错误
# 添加向量到索引: 100% 100000000/100000000 [7:52:27<00:00, 3527.64vec/s]
# 索引构建完成，共添加 100000000 个向量
# 索引构建时间: 28347.55 秒
# 索引已保存到: /home/xuyifei/projects/bi_index/test_data/benchmark_faiss/sift100m_m64.faiss
# 索引文件大小: 74780.17 MB
#
# ===== 开始查询测试 =====
# 加载索引: /home/xuyifei/projects/bi_index/test_data/benchmark_faiss/sift100m_m64.faiss
# 读取查询向量: /home/xuyifei/ann_data/sift100m/query.fvecs
# 检测到向量维度: 128
# 读取到文件末尾，共读取 1000 个向量
# 读取到 1000 个查询向量
# 读取groundtruth: /home/xuyifei/ann_data/sift100m/groundtruth.ivecs
# 读取到 1000 个groundtruth条目
# 开始查询，k=100, efSearch=100
# 查询完成，耗时: 1.21 秒
# 平均每个查询耗时: 1.21 毫秒
# 召回率@k: 0.9109
#
# ===== 最终评估结果汇总 =====
# 索引构建时间: 28347.55 秒
# 索引文件大小: 74780.17 MB
# 总查询时间: 1.21 秒
# 平均查询时间: 1.21 毫秒
# 召回率@100: 0.9109
#
# ===== 峰值内存信息已在上方内存分析中显示 =====

# 总查询时间: 0.77 秒
# 平均查询时间: 0.77 毫秒
# 召回率@1: 0.9790

# 总查询时间: 0.74 秒
# 平均查询时间: 0.74 毫秒
# 召回率@10: 0.8955

# 总查询时间: 1.99 秒
# 平均查询时间: 1.99 毫秒
# 召回率@100: 0.9825
