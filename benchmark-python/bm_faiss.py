import faiss
import numpy as np
import os
import datetime
import logging
import time
from tqdm import tqdm
import argparse

def get_element_size(dtype):
    """根据数据类型获取单个元素的字节大小"""
    if dtype == np.float32:
        return 4
    elif dtype in (np.uint8, np.int8):
        return 1
    elif dtype == np.int32:
        return 4
    else:
        raise ValueError(f"不支持的数据类型: {dtype}")

def read_bin_header(file_path):
    """读取bin文件的头部信息（n和dim）"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")

    with open(file_path, 'rb') as f:
        n_bytes = f.read(4)
        if len(n_bytes) != 4:
            raise ValueError("文件头部不完整，无法读取向量数量")
        n = np.frombuffer(n_bytes, dtype=np.uint32)[0]

        dim_bytes = f.read(4)
        if len(dim_bytes) != 4:
            raise ValueError("文件头部不完整，无法读取向量维度")
        dim = np.frombuffer(dim_bytes, dtype=np.int32)[0]

        return int(n), int(dim)

def read_bin_chunk(file_path, dtype, chunk_size, start_idx=0):
    """分块读取bin文件中的向量（返回原始类型数组和float32数组）"""
    if not os.path.exists(file_path):
        print(f"文件不存在: {file_path}")
        return None, None, 0

    try:
        total_n, dim = read_bin_header(file_path)
    except Exception as e:
        print(f"读取文件头部失败: {e}")
        return None, None, 0

    element_size = get_element_size(dtype)
    vec_size = dim * element_size
    data_start_offset = 8

    start_offset = int(data_start_offset) + int(start_idx) * int(vec_size)
    if start_offset >= os.path.getsize(file_path):
        return None, None, 0

    max_possible = total_n - start_idx
    if max_possible <= 0:
        return None, None, 0
    read_count = min(chunk_size, max_possible)

    with open(file_path, 'rb') as f:
        try:
            f.seek(start_offset)
        except Exception as e:
            print(e)
            print(start_offset,type(start_offset))
        data_bytes = f.read(read_count * vec_size)
        if len(data_bytes) != read_count * vec_size:
            print(f"读取不完整，预期 {read_count * vec_size} 字节，实际 {len(data_bytes)} 字节")
            read_count = len(data_bytes) // vec_size
            if read_count <= 0:
                return None, None, 0

        # 解析为原始类型和float32（原始类型用于整数索引训练，float32用于接口输入）
        raw_data = np.frombuffer(data_bytes, dtype=dtype).reshape(read_count, dim)
        float_data = raw_data.astype(np.float32)  # 统一转为float32供FAISS接口使用

    return raw_data, float_data, read_count

def read_bin_vectors(file_path, dtype):
    """一次性读取整个bin文件的向量"""
    n, dim = read_bin_header(file_path)
    _, float_vectors, _ = read_bin_chunk(file_path, dtype, n, 0)
    return float_vectors, n, dim

def read_gt_bin(file_path, vec_dtype):
    n, dim = read_bin_header(file_path)
    fs = os.path.getsize(file_path)
    ids_bytes = 4 * n * dim
    dist_bytes = 4 * n * dim
    with open(file_path, 'rb') as f:
        f.seek(8)
        if fs == 8 + ids_bytes:
            data_bytes = f.read(ids_bytes)
            if len(data_bytes) != ids_bytes:
                raise ValueError("groundtruth文件不完整")
            gts = np.frombuffer(data_bytes, dtype=np.int32).reshape(n, dim)
            return gts, None
        elif fs == 8 + ids_bytes + dist_bytes:
            ids_buf = f.read(ids_bytes)
            if len(ids_buf) != ids_bytes:
                raise ValueError("groundtruth文件不完整")
            dists_buf = f.read(dist_bytes)
            if len(dists_buf) != dist_bytes:
                raise ValueError("groundtruth文件不完整")
            gts = np.frombuffer(ids_buf, dtype=np.int32).reshape(n, dim)
            dist_dtype = np.float32 if vec_dtype == np.float32 else np.int32
            gt_dists = np.frombuffer(dists_buf, dtype=dist_dtype).reshape(n, dim)
            return gts, gt_dists
        else:
            raise ValueError("不支持的groundtruth文件大小")

def build_hnsw_index(base_path, index_path, dtype, distance='l2', chunk_size=100000, M=16, efConstruction=200, n=0):
    """构建HNSW索引：float32用IndexHNSWFlat，uint8/int8用IndexHNSWSQ（保留原始类型）"""
    if not os.path.exists(base_path):
        raise FileNotFoundError(f"基础向量文件不存在: {base_path}")

    total_n, dim = read_bin_header(base_path)
    print(f"基础向量信息: 数量={total_n}, 维度={dim}, 数据类型={dtype}, 距离类型={distance}")

    try:
        n_int = int(n) if n is not None else 0
    except Exception:
        n_int = 0
    if n_int <= 0:
        target_total = total_n
    else:
        target_total = min(n_int, total_n)
    print(f"用于构建索引的基础向量数量: {target_total}")

    # 设置距离类型
    if distance == 'l2':
        metric = faiss.METRIC_L2
    elif distance == 'inner_product':
        metric = faiss.METRIC_INNER_PRODUCT
    else:
        raise ValueError(f"不支持的距离类型: {distance}")

    # 根据数据类型选择索引
    if dtype == np.float32:
        # float32使用原始HNSWFlat（存储float32）
        print(f"创建HNSWFlat索引（float32存储），维度: {dim}, M: {M}, efConstruction: {efConstruction}")
        index = faiss.IndexHNSWFlat(int(dim), int(M//2), metric)
        index.hnsw.efConstruction = efConstruction
        is_integer_index = False
    else:
        # uint8/int8使用HNSWSQ（存储原始整数类型）
        if dtype == np.uint8:
            qtype = faiss.ScalarQuantizer.QT_8bit_direct  # 存储为uint8
        else:  # int8
            qtype = faiss.ScalarQuantizer.QT_8bit_direct_signed   # 存储为int8
        print(f"创建HNSWSQ索引（{dtype}存储），维度: {dim}, M: {M}, efConstruction: {efConstruction}")
        index = faiss.IndexHNSWSQ(int(dim), qtype, int(M//2))
        index.hnsw.efConstruction = efConstruction
        is_integer_index = True

    # 分块读取并添加向量
    start_time = time.time()
    start_idx = 0
    total_count = 0

    # 整数索引需要先训练量化器（用第一块数据作为样本）
    if is_integer_index:
        print("训练量化器（整数类型索引）...")
        _, train_vectors, _ = read_bin_chunk(base_path, dtype, min(100000, target_total), 0)
        index.train(train_vectors)

    with tqdm(total=target_total, unit='vec', desc='添加向量到索引') as pbar:
        while True:
            remaining = target_total - start_idx
            if remaining <= 0:
                break
            raw_vectors, float_vectors, count = read_bin_chunk(base_path, dtype, min(chunk_size, remaining), start_idx)

            if count == 0:
                break

            # 内积计算时归一化（仅对float32或整数转换的float32有效）
            if distance == 'inner_product':
                faiss.normalize_L2(float_vectors)

            index.add(float_vectors)  # 接口统一输入float32，内部会按索引类型存储
            total_count += count
            start_idx += count
            pbar.update(count)

    build_time = time.time() - start_time
    print(f"索引构建完成，共添加 {total_count} 个向量（预期 {target_total} 个）")
    print(f"索引构建时间: {build_time:.2f} 秒")

    faiss.write_index(index, index_path)
    print(f"索引已保存到: {index_path}")

    index_size = os.path.getsize(index_path)
    print(f"索引文件大小: {index_size / (1024 * 1024):.2f} MB")

    return index, build_time, index_size

def evaluate_index(index_path, query_path, groundtruth_path, dtype, distance, k_efSearch_list):
    """评估索引性能（兼容HNSWFlat和HNSWSQ）"""
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"索引文件不存在: {index_path}")
    if not os.path.exists(query_path):
        raise FileNotFoundError(f"查询文件不存在: {query_path}")
    if not os.path.exists(groundtruth_path):
        raise FileNotFoundError(f"Groundtruth文件不存在: {groundtruth_path}")

    index = faiss.read_index(index_path)
    print(f"加载索引: {index_path}（类型: {type(index).__name__}）")

    queries, query_n, query_dim = read_bin_vectors(query_path, dtype)
    if queries is None:
        raise ValueError("查询文件为空: " + query_path)
    print(f"读取到 {query_n} 个查询向量，维度 {query_dim}")

    if distance == 'inner_product':
        faiss.normalize_L2(queries)

    gt_ids, gt_dists = read_gt_bin(groundtruth_path, dtype)
    print(f"读取到 {gt_ids.shape[0]} 个groundtruth条目，每个条目维度 {gt_ids.shape[1]}")

    if query_n != gt_ids.shape[0]:
        raise ValueError(f"查询数量与groundtruth数量不匹配: {query_n} vs {gt_ids.shape[0]}")

    for idx, (k, efSearch) in enumerate([(1, 1)] + k_efSearch_list):
        if k > gt_ids.shape[1]:
            logging.warning(f"k={k} 超过groundtruth的维度 {gt_ids.shape[1]}，跳过该配置")
            continue

        start_time = time.time()
        index.hnsw.efSearch = efSearch
        distances, predictions = index.search(queries, k)
        query_time = time.time() - start_time

        def eq_dist(iq, a_idx, b_idx):
            if gt_dists is None:
                return False
            if gt_dists.dtype == np.float32:
                a = gt_dists[iq, a_idx]
                b = gt_dists[iq, b_idx]
                return abs(float(a) - float(b)) <= 1e-8
            else:
                a = gt_dists[iq, a_idx]
                b = gt_dists[iq, b_idx]
                return int(a) == int(b)

        total_hit = 0
        for i in range(query_n):
            preds = predictions[i]
            preds_set = set(preds[:k])
            if gt_dists is not None and k < gt_ids.shape[1] and eq_dist(i, k-1, k):
                pvt = k - 1
                while pvt > 0 and eq_dist(i, pvt-1, pvt):
                    pvt -= 1
                h = 0
                for j in range(pvt):
                    if gt_ids[i, j] in preds_set:
                        h += 1
                ed = k
                while ed < gt_ids.shape[1] and eq_dist(i, ed-1, ed):
                    ed += 1
                h1 = 0
                for j in range(pvt, ed):
                    if gt_ids[i, j] in preds_set:
                        h1 += 1
                h += min(h1, k - pvt)
                total_hit += h
            else:
                h = 0
                upto = min(k, gt_ids.shape[1])
                for j in range(upto):
                    if gt_ids[i, j] in preds_set:
                        h += 1
                total_hit += h
        recall = total_hit / (query_n * k)

        dist_type = "float" if dtype == np.float32 else "int"

        if idx > 0:
            logging.info(
                f"配置 {idx}: k={k}, efSearch={efSearch}, "
                f"耗时: {query_time:.4f} 秒, QPS: {query_n / query_time:.2f}, "
                f"召回率@{k}: {recall:.4f}, 数据距离类型: {dist_type}, 索引距离类型: {distance}"
            )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='FAISS HNSW索引工具（支持整数类型存储）')
    parser.add_argument('operation', type=str, choices=['build', 'search', 'build-search'],
                        help='操作类型：build（仅构建）、search（仅搜索）、build-search（构建并搜索）')

    parser.add_argument('--dtype', type=str, choices=['float32', 'uint8', 'int8'],
                        required=True, help='向量数据类型（base和query的类型）')
    parser.add_argument('--distance', type=str, choices=['l2', 'inner_product'],
                        default='l2', help='距离计算类型')
    parser.add_argument('--M', type=int, default=16, help='HNSW的M参数（仅构建时有效）')
    parser.add_argument('--efConstruction', type=int, default=200, help='构建时的ef参数')
    parser.add_argument('--chunk_size', type=int, default=100000, help='分块读取数量')
    parser.add_argument('--threads', type=int, default=None, help='FAISS线程数（缺省为CPU核心数）')
    parser.add_argument('--n', type=int, default=0, help='构建索引仅使用base的前n个向量（0表示全部）')

    parser.add_argument('--base_path', type=str, help='基础向量bin文件路径（构建时必填）')
    parser.add_argument('--query_path', type=str, help='查询向量bin文件路径（搜索时必填）')
    parser.add_argument('--gt_path', type=str, help='groundtruth bin文件路径（搜索时必填）')
    parser.add_argument('--index_path', type=str, required=True, help='索引文件路径')
    parser.add_argument('--k_ef', type=str, help='搜索参数列表，格式: k:ef,k:ef,...')

    args = parser.parse_args()

    # 参数校验
    if args.operation in ['build', 'build-search'] and not args.base_path:
        parser.error(f"操作 {args.operation} 需要指定 --base_path")
    if args.operation in ['search', 'build-search']:
        if not args.query_path or not args.gt_path:
            parser.error(f"操作 {args.operation} 需要指定 --query_path 和 --gt_path")
        if args.operation == 'search' and not os.path.exists(args.index_path):
            parser.error(f"搜索操作需要索引文件存在，但 {args.index_path} 不存在")

    # 转换dtype
    dtype_mapping = {
        'float32': np.float32,
        'uint8': np.uint8,
        'int8': np.int8
    }
    dtype = dtype_mapping[args.dtype]

    # 初始化日志
    current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = os.path.dirname(args.index_path)
    os.makedirs(log_dir, exist_ok=True)
    log_filename = f"{log_dir}/{current_time}_{args.operation}_{os.path.basename(args.index_path)}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(message)s",
        handlers=[
            logging.FileHandler(log_filename, encoding="utf-8"),
            logging.StreamHandler()
        ]
    )
    logging.info(f"操作类型: {args.operation}")
    logging.info(f"测试参数: {args}")
    cpu_cnt = os.cpu_count() or 1
    th = int(cpu_cnt) if (args.threads is None or args.threads <= 0) else min(int(args.threads), int(cpu_cnt))
    if args.threads is not None and args.threads > 0 and th < int(args.threads):
        logging.info(f"线程数超过CPU核心数，已限制为: {th}")
    try:
        faiss.omp_set_num_threads(th)
        logging.info(f"线程数设置为: {th}")
    except Exception as e:
        logging.warning(f"设置线程数失败: {e}")

    k_efSearch_list = [
        (1,2), (1,3), (1,5), (1,10), (1,20),
        (10,5), (10,10), (10,30), (10,50), (10,70), (10,100),
        (100,30), (100,50), (100,100), (100,150), (100,200), (100,300), (100,400)
    ]
    if args.operation in ['search', 'build-search'] and args.k_ef:
        tokens = args.k_ef.split(',')
        parsed = []
        for t in tokens:
            t = t.strip()
            if not t:
                continue
            if ':' not in t:
                parser.error(f"无效的 --k_ef 项: {t}")
            a, b = t.split(':', 1)
            try:
                ka = int(a.strip())
                eb = int(b.strip())
            except ValueError:
                parser.error(f"--k_ef 中必须是整数: {t}")
            parsed.append((ka, eb))
        if not parsed:
            parser.error("--k_ef 解析后为空")
        k_efSearch_list = parsed
    try:
        k_efSearch_list = sorted(k_efSearch_list, key=lambda x: (int(x[0]), int(x[1])))
    except Exception:
        parser.error("k_efSearch_list 排序失败，请检查参数格式是否为整数对")
    # 执行操作
    if args.operation in ['build', 'build-search']:
        print("===== 开始构建索引 =====")
        index, build_time, index_size = build_hnsw_index(
            base_path=args.base_path,
            index_path=args.index_path,
            dtype=dtype,
            distance=args.distance,
            chunk_size=args.chunk_size,
            M=args.M,
            efConstruction=args.efConstruction,
            n=args.n
        )
        logging.info(f"索引构建完成: 耗时 {build_time:.2f} 秒, 大小 {index_size / (1024*1024):.2f} MB")

    if args.operation in ['search', 'build-search']:
        print("\n===== 开始查询测试 =====")
        evaluate_index(
            index_path=args.index_path,
            query_path=args.query_path,
            groundtruth_path=args.gt_path,
            dtype=dtype,
            distance=args.distance,
            k_efSearch_list=k_efSearch_list
        )
