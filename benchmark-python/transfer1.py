import numpy as np
import os

def convert_float_to_uint8(input_path, output_path):
    # 检查输入文件是否存在
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"输入文件不存在: {input_path}")

    # 读取文件头部信息（n和dim）
    with open(input_path, 'rb') as f:
        # 读取向量数量（4字节无符号整数）
        n_bytes = f.read(4)
        n = np.frombuffer(n_bytes, dtype=np.uint32)[0]

        # 读取维度（4字节整数）
        dim_bytes = f.read(4)
        dim = np.frombuffer(dim_bytes, dtype=np.int32)[0]

        # 读取所有float32向量数据
        float_size = 4  # float32占4字节
        total_bytes = n * dim * float_size
        data_bytes = f.read(total_bytes)
        if len(data_bytes) != total_bytes:
            raise ValueError(f"文件不完整，预期 {total_bytes} 字节，实际读取 {len(data_bytes)} 字节")

        # 转换为float32数组
        float_vectors = np.frombuffer(data_bytes, dtype=np.float32).reshape(n, dim)

    # 计算原始float数据的最大最小值
    original_min = float_vectors.min()
    original_max = float_vectors.max()
    print(f"原始float向量分量的最小值: {original_min:.6f}")
    print(f"原始float向量分量的最大值: {original_max:.6f}")

    # 数据转换：四舍五入到整数，然后裁剪到0-256范围
    rounded = np.round(float_vectors)  # 四舍五入
    clipped = np.clip(rounded, 0, 256)  # 小于0设为0，大于256设为256
    uint8_vectors = clipped.astype(np.uint8)  # 转换为uint8类型

    # 写入输出文件
    with open(output_path, 'wb') as f:
        # 写入头部（n和dim，格式与输入一致）
        f.write(n.astype(np.uint32).tobytes())
        f.write(dim.astype(np.int32).tobytes())

        # 写入uint8向量数据
        f.write(uint8_vectors.tobytes())

    print(f"转换完成，uint8文件已保存至: {output_path}")
    print(f"uint8文件大小: {os.path.getsize(output_path) / (1024 * 1024):.2f} MB")

# 输入输出文件路径
# input_file = "/data1/xuyifei/ann_data/sift1m/base.fbin"
# output_file = "/data1/xuyifei/ann_data/sift1m/base_uint8.bin"

input_file="/data1/xuyifei/ann_data/sift1m/sift1m_query.fbin"
output_file="/data1/xuyifei/ann_data/sift1m/sift1m_query_uint8.bin"

# 执行转换
convert_float_to_uint8(input_file, output_file)