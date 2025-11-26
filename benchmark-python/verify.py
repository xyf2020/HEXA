import argparse
import numpy as np
import os
import time
from tqdm import tqdm

def _el_size(dtype):
    if dtype == np.float32:
        return 4
    if dtype in (np.uint8, np.int8):
        return 1
    if dtype == np.int32:
        return 4
    raise ValueError("unsupported dtype")

def read_header(path):
    with open(path, "rb") as f:
        n = np.frombuffer(f.read(4), dtype=np.uint32)[0]
        dim = np.frombuffer(f.read(4), dtype=np.int32)[0]
    return int(n), int(dim)

def memmap_vectors(path, dtype):
    n, dim = read_header(path)
    mm = np.memmap(path, dtype=dtype, mode="r", offset=8, shape=(n, dim))
    return mm, n, dim

def read_gt(path):
    n, dim = read_header(path)
    with open(path, "rb") as f:
        f.seek(8)
        buf = f.read(n * dim * _el_size(np.int32))
    return np.frombuffer(buf, dtype=np.int32).reshape(n, dim)

def compute_l2(q, x):
    d = x - q
    return np.einsum("ij,ij->i", d, d)

def compute_ip(q, x):
    return x @ q

def write_gt(path, gt):
    n, dim = gt.shape
    with open(path, "wb") as f:
        f.write(np.uint32(n).tobytes())
        f.write(np.int32(dim).tobytes())
        f.write(np.asarray(gt, dtype=np.int32).tobytes())

def unique_output_path(orig_gt_path, distance, k):
    base = os.path.basename(orig_gt_path)
    name, _ = os.path.splitext(base)
    ts = time.strftime("%Y%m%d_%H%M%S")
    cand = f"sorted_{name}_{distance}_k{k}_{ts}.bin"
    out_dir = os.path.join(os.path.dirname(__file__))
    out = os.path.join(out_dir, cand)
    idx = 1
    while os.path.exists(out):
        cand = f"sorted_{name}_{distance}_k{k}_{ts}_{idx}.bin"
        out = os.path.join(out_dir, cand)
        idx += 1
    return out

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--query_path", required=True)
    p.add_argument("--base_path", required=True)
    p.add_argument("--gt_path", required=True)
    p.add_argument("--dtype", choices=["float32", "uint8", "int8"], required=True)
    p.add_argument("--distance", choices=["l2", "inner_product"], default="l2")
    p.add_argument("--k", type=int, default=None, help="验证的前K，缺省为groundtruth列数")
    args = p.parse_args()

    dtype_map = {"float32": np.float32, "uint8": np.uint8, "int8": np.int8}
    dtype = dtype_map[args.dtype]
    if not os.path.exists(args.query_path):
        raise FileNotFoundError(args.query_path)
    if not os.path.exists(args.base_path):
        raise FileNotFoundError(args.base_path)
    if not os.path.exists(args.gt_path):
        raise FileNotFoundError(args.gt_path)

    t0 = time.time()
    queries_mm, nq, dimq = memmap_vectors(args.query_path, dtype)
    base_mm, nb, dimb = memmap_vectors(args.base_path, dtype)
    gt = read_gt(args.gt_path)
    if nq != gt.shape[0]:
        raise ValueError(f"query size mismatch {nq} vs {gt.shape[0]}")
    if dimq != dimb:
        raise ValueError(f"dim mismatch {dimq} vs {dimb}")
    k = gt.shape[1] if args.k is None else min(args.k, gt.shape[1])

    ok = 0
    bad = 0
    first_break_pos = []
    max_violation = 0.0
    tol = 1e-7
    sorted_gt = np.array(gt, copy=True)
    for i in tqdm(range(nq)):
        ids = gt[i, :k]
        x = np.asarray(base_mm[ids], dtype=np.float32)
        q = np.asarray(queries_mm[i], dtype=np.float32)
        if np.max(ids) >= nb or np.min(ids) < 0:
            raise ValueError("groundtruth contains out-of-range base id")
        if args.distance == "l2":
            d = compute_l2(q, x)
            monotonic = np.all(d[:-1] <= d[1:] + tol)
            order = np.argsort(d)
            if monotonic:
                ok += 1
            else:
                bad += 1
                j = int(np.argmax(d[:-1] > d[1:] + tol))
                first_break_pos.append(j)
                v = float(d[j] - d[j + 1])
                if v > max_violation:
                    max_violation = v
        else:
            s = compute_ip(q, x)
            monotonic = np.all(s[:-1] >= s[1:] - tol)
            order = np.argsort(-s)
            if monotonic:
                ok += 1
            else:
                bad += 1
                j = int(np.argmax(s[:-1] < s[1:] - tol))
                first_break_pos.append(j)
                v = float(s[j + 1] - s[j])
                if v > max_violation:
                    max_violation = v
        sorted_gt[i, :k] = ids[order]

    total = ok + bad
    ratio = ok / total if total else 0.0
    print(f"queries: {nq}, k: {k}, distance: {args.distance}")
    print(f"sorted rows: {ok}, unsorted rows: {bad}, ratio: {ratio:.6f}")
    if bad:
        pos_hist = np.bincount(np.array(first_break_pos), minlength=k)
        top_pos = np.argsort(pos_hist)[::-1][:10]
        print("first_break_top_positions:")
        for pos in top_pos:
            cnt = int(pos_hist[pos])
            if cnt == 0:
                continue
            print(f"pos {pos}: {cnt}")
    print(f"max_violation: {max_violation:.8f}")
    print(f"load_time: {time.time() - t0:.3f}s")
    out_path = unique_output_path(args.gt_path, args.distance, k)
    write_gt(out_path, sorted_gt)
    print(f"sorted groundtruth saved: {out_path}")

if __name__ == "__main__":
    main()