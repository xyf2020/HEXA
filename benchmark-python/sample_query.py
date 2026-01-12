import numpy as np
import argparse
import os
import struct

def sample_binary_vectors_efficient(input_path, output_path, sample_num, dtype_str):
    """
    高效采样二进制向量文件（仅小端序，仅读取需要的样本，不加载全量数据）
    参数:
        input_path: 输入二进制文件路径
        output_path: 输出二进制文件路径
        sample_num: 要采样的样本数量
        dtype_str: 数据类型，可选: 'float' (float32), 'uint8', 'int8'
    """
    # 数据类型映射（包含字节数，仅小端序）
    dtype_config = {
        'float': {'np_type': np.float32, 'bytes': 4},
        'uint8': {'np_type': np.uint8, 'bytes': 1},
        'int8': {'np_type': np.int8, 'bytes': 1}
    }
    
    # 输入验证
    if dtype_str not in dtype_config:
        raise ValueError(f"数据类型必须是 {list(dtype_config.keys())} 中的一种")
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"输入文件不存在: {input_path}")
    if sample_num <= 0:
        raise ValueError("采样数量必须是正整数")
    
    # 1. 仅读取文件头部（n和dim，小端序int32）
    with open(input_path, 'rb') as f:
        # 读取前4字节（n）和接下来4字节（dim）
        n_bytes = f.read(4)
        dim_bytes = f.read(4)
        if len(n_bytes) != 4 or len(dim_bytes) != 4:
            raise ValueError("文件格式错误：头部（n/dim）读取不完整（需各4字节）")
        
        # 小端序解析int32
        n = struct.unpack('<i', n_bytes)[0]
        dim = struct.unpack('<i', dim_bytes)[0]
        
        # 基础校验
        if n <= 0 or dim <= 0:
            raise ValueError(f"无效的n({n})或dim({dim})，必须为正整数")
        if sample_num > n:
            raise ValueError(f"采样数量({sample_num})超过总样本数({n})")
    
    # 2. 计算关键参数（单样本字节数、文件头部大小）
    dtype_info = dtype_config[dtype_str]
    sample_byte_size = dim * dtype_info['bytes']  # 单个样本的总字节数
    header_size = 8  # 头部n(4)+dim(4)的固定字节数
    
    # 3. 生成随机采样索引（无重复，排序减少seek次数）
    np.random.seed(42)  # 随机种子，删除则每次采样结果不同
    sample_indices = np.random.choice(n, size=sample_num, replace=False)
    sample_indices.sort()  # 排序索引，提升文件读取效率
    
    # 4. 逐索引读取目标样本并写入输出文件
    with open(input_path, 'rb') as f_in, open(output_path, 'wb') as f_out:
        # 写入输出文件头部：新的n（采样数）+ 原dim
        f_out.write(struct.pack('<i', sample_num))
        f_out.write(struct.pack('<i', dim))
        
        # 遍历采样索引，仅读取需要的样本
        for idx in sample_indices:
            # 计算样本在输入文件中的偏移量
            offset = header_size + idx * sample_byte_size
            
            # 定位到样本位置并读取
            f_in.seek(offset)
            sample_data = f_in.read(sample_byte_size)
            
            # 校验样本数据完整性
            if len(sample_data) != sample_byte_size:
                raise ValueError(f"样本{idx}读取不完整：预期{sample_byte_size}字节，实际{len(sample_data)}字节")
            
            # 直接写入输出文件（无需转换数组，最大化效率）
            f_out.write(sample_data)
    
    print(f"✅ 高效采样完成！")
    print(f"📊 原文件：{n}个样本，维度{dim}，单样本大小{sample_byte_size}字节")
    print(f"📤 采样结果：{sample_num}个样本，维度{dim}")
    print(f"💾 输出文件：{output_path}")
    print(f"💡 内存占用：仅缓存采样的{sample_num}个样本（极低）")

if __name__ == "__main__":
    # 简化的命令行参数（移除字节序）
    parser = argparse.ArgumentParser(description='高效采样二进制向量文件（仅小端序，低内存）')
    parser.add_argument('--input', required=True, help='输入二进制文件路径')
    parser.add_argument('--output', required=True, help='输出二进制文件路径')
    parser.add_argument('--sample_num', type=int, required=True, help='要采样的样本数量')
    parser.add_argument('--dtype', required=True, choices=['float', 'uint8', 'int8'], 
                        help='数据类型，可选: float (float32), uint8, int8')
    
    args = parser.parse_args()
    
    # 执行采样逻辑
    try:
        sample_binary_vectors_efficient(args.input, args.output, args.sample_num, args.dtype)
    except Exception as e:
        print(f"❌ 采样失败：{e}")
