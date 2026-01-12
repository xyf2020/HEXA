import numpy as np
import argparse
import os
import struct
from tqdm import trange


def synthesize_binary_vectors(input_path, output_path, gen_num, m, dtype_str, seed):
    dtype_config = {
        "float": {"np_type": np.float32, "bytes": 4},
        "uint8": {"np_type": np.uint8, "bytes": 1},
        "int8": {"np_type": np.int8, "bytes": 1},
    }

    if dtype_str not in dtype_config:
        raise ValueError(f"数据类型必须是 {list(dtype_config.keys())} 中的一种")
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"输入文件不存在: {input_path}")
    if gen_num <= 0:
        raise ValueError("生成数量必须是正整数")

    with open(input_path, "rb") as f:
        n_bytes = f.read(4)
        dim_bytes = f.read(4)
        if len(n_bytes) != 4 or len(dim_bytes) != 4:
            raise ValueError("文件格式错误：头部（n/dim）读取不完整")
        n = struct.unpack("<i", n_bytes)[0]
        dim = struct.unpack("<i", dim_bytes)[0]

        if n <= 0 or dim <= 0:
            raise ValueError(f"无效的n({n})或dim({dim})，必须为正整数")

    if m <= 0:
        raise ValueError("m 必须为正整数")
    if m > dim:
        raise ValueError(f"m({m}) 不能大于维度 dim({dim})")
    if m > n:
        raise ValueError(f"m({m}) 不能大于基向量数量 n({n})")

    dtype_info = dtype_config[dtype_str]
    element_bytes = dtype_info["bytes"]
    expected_size = 8 + n * dim * element_bytes
    actual_size = os.path.getsize(input_path)
    if actual_size < expected_size:
        raise ValueError("文件大小与头部信息不一致")

    data = np.memmap(
        input_path,
        dtype=dtype_info["np_type"],
        mode="r",
        offset=8,
        shape=(n, dim),
    )

    np.random.seed(seed)

    with open(output_path, "wb") as f_out:
        f_out.write(struct.pack("<i", gen_num))
        f_out.write(struct.pack("<i", dim))

        for _ in trange(gen_num):
            perm = np.random.permutation(dim)
            base_sizes = np.ones(m, dtype=int)
            remaining = dim - m
            if remaining > 0:
                probs = np.full(m, 1.0 / m)
                extra = np.random.multinomial(remaining, probs)
                sizes = base_sizes + extra
            else:
                sizes = base_sizes
            indices_segments = []
            start = 0
            for size in sizes:
                end = start + size
                indices_segments.append(perm[start:end])
                start = end

            base_indices = np.random.randint(0, n, size=m)
            new_vec = np.empty(dim, dtype=dtype_info["np_type"])

            for seg_idx in range(m):
                src_idx = base_indices[seg_idx]
                dims_idx = indices_segments[seg_idx]
                new_vec[dims_idx] = data[src_idx, dims_idx]

            f_out.write(new_vec.tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="根据 base 向量合成新的向量")
    parser.add_argument("--input", required=True, help="输入 base 二进制文件路径")
    parser.add_argument("--output", required=True, help="输出合成二进制文件路径")
    parser.add_argument("--gen_num", type=int, required=True, help="要生成的向量数量")
    parser.add_argument("--m", type=int, required=True, help="每个向量划分的段数 m")
    parser.add_argument(
        "--dtype",
        required=True,
        choices=["float", "uint8", "int8"],
        help="数据类型: float (float32), uint8, int8",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子，默认 42",
    )

    args = parser.parse_args()

    try:
        synthesize_binary_vectors(
            args.input, args.output, args.gen_num, args.m, args.dtype, args.seed
        )
    except Exception as e:
        print(f"合成失败: {e}")
