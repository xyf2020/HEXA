import os
import struct
import argparse
import numpy as np
from tqdm import tqdm
import torch

def set_threads(t):
    t = max(1, min(24, int(t)))
    os.environ["OMP_NUM_THREADS"] = str(t)
    os.environ["OPENBLAS_NUM_THREADS"] = str(t)
    os.environ["MKL_NUM_THREADS"] = str(t)
    os.environ["NUMEXPR_NUM_THREADS"] = str(t)

def read_fbin(path):
    with open(path, "rb") as f:
        hdr = f.read(8)
        n, d = struct.unpack("<ii", hdr)
        X = np.fromfile(f, dtype=np.float32, count=n * d)
    X = X.reshape(n, d).astype(np.float32, copy=False)
    return n, d, X

def write_ids_fbin(path, ids):
    n = ids.shape[0]
    k = 1
    with open(path, "wb") as f:
        f.write(struct.pack("<ii", n, k))
        f.write(np.asarray(ids, dtype=np.int32).tobytes())

def write_dists_fbin(path, dists):
    n = dists.shape[0]
    k = 1
    with open(path, "wb") as f:
        f.write(struct.pack("<ii", n, k))
        f.write(np.asarray(dists, dtype=np.float32).tobytes())

def compute_exact_nn(base_path, out_dir, threads=24, limit_n=0, qb=4000, bb=20000):
    set_threads(threads)
    n, d, X = read_fbin(base_path)
    if limit_n and limit_n > 0:
        n = min(n, int(limit_n))
        X = X[:n]
    y2 = (X * X).sum(axis=1, dtype=np.float32)
    XT = X.T.copy()
    nn_ids = np.empty(n, dtype=np.int32)
    nn_dists = np.empty(n, dtype=np.float32)
    for q_start in tqdm(range(0, n, qb)):
        q_end = min(q_start + qb, n)
        Q = X[q_start:q_end]
        x2 = (Q * Q).sum(axis=1, dtype=np.float32)
        best_d = np.full(Q.shape[0], np.inf, dtype=np.float32)
        best_i = np.full(Q.shape[0], -1, dtype=np.int32)
        for b_start in range(0, n, bb):
            b_end = min(b_start + bb, n)
            dots = Q @ XT[:, b_start:b_end]
            dists = x2[:, None] + y2[b_start:b_end][None, :] - 2.0 * dots
            os1 = max(q_start, b_start)
            oe1 = min(q_end, b_end)
            if oe1 > os1:
                rr = np.arange(os1, oe1) - q_start
                cc = np.arange(os1, oe1) - b_start
                dists[rr, cc] = np.inf
            cur_min_idx = np.argmin(dists, axis=1)
            cur_min_val = dists[np.arange(dists.shape[0]), cur_min_idx]
            upd = cur_min_val < best_d
            if np.any(upd):
                best_d[upd] = cur_min_val[upd]
                best_i[upd] = b_start + cur_min_idx[upd]
        nn_ids[q_start:q_end] = best_i
        nn_dists[q_start:q_end] = best_d
    out_ids = os.path.join(out_dir, "deep1m_exact_nn_ids.fbin")
    out_dists = os.path.join(out_dir, "deep1m_exact_nn_dists.fbin")
    write_ids_fbin(out_ids, nn_ids)
    write_dists_fbin(out_dists, nn_dists)
    return out_ids, out_dists
def compute_exact_nn_gpu(base_path, out_dir, limit_n=0, qb=4000, bb=20000, device="cuda"):
    n, d, X = read_fbin(base_path)
    if limit_n and limit_n > 0:
        n = min(n, int(limit_n))
        X = X[:n]
    nn_ids = np.empty(n, dtype=np.int32)
    nn_dists = np.empty(n, dtype=np.float32)
    dev = torch.device(device)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    with torch.no_grad():
        for q_start in tqdm(range(0, n, qb)):
            q_end = min(q_start + qb, n)
            Q_cpu = torch.from_numpy(X[q_start:q_end]).pin_memory()
            Q = Q_cpu.to(dev, dtype=torch.float32, non_blocking=True)
            x2 = torch.sum(Q * Q, dim=1)
            best_d = torch.full((Q.shape[0],), float("inf"), dtype=torch.float32, device=dev)
            best_i = torch.full((Q.shape[0],), -1, dtype=torch.int32, device=dev)
            for b_start in range(0, n, bb):
                b_end = min(b_start + bb, n)
                B_cpu = torch.from_numpy(X[b_start:b_end]).pin_memory()
                B = B_cpu.to(dev, dtype=torch.float32, non_blocking=True)
                y2 = torch.sum(B * B, dim=1)
                dots = Q @ B.T
                dists = x2[:, None] + y2[None, :] - 2.0 * dots
                os1 = max(q_start, b_start)
                oe1 = min(q_end, b_end)
                if oe1 > os1:
                    rr = torch.arange(os1, oe1, device=dev) - q_start
                    cc = torch.arange(os1, oe1, device=dev) - b_start
                    dists[rr.long(), cc.long()] = float("inf")
                cur_min_idx = torch.argmin(dists, dim=1)
                cur_min_val = dists[torch.arange(dists.shape[0], device=dev), cur_min_idx]
                upd = cur_min_val < best_d
                if torch.any(upd):
                    best_d = torch.where(upd, cur_min_val, best_d)
                    best_i = torch.where(upd, (b_start + cur_min_idx).to(torch.int32), best_i)
            nn_ids[q_start:q_end] = best_i.cpu().numpy()
            nn_dists[q_start:q_end] = best_d.cpu().numpy()
    out_ids = os.path.join(out_dir, "deep1m_exact_nn_ids.fbin")
    out_dists = os.path.join(out_dir, "deep1m_exact_nn_dists.fbin")
    write_ids_fbin(out_ids, nn_ids)
    write_dists_fbin(out_dists, nn_dists)
    return out_ids, out_dists

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="/home/xuyifei/ann_data/sift1m/base.fbin")
    p.add_argument("--out_dir", default="/home/xuyifei/projects/bi_index/test_data")
    p.add_argument("--threads", type=int, default=24)
    p.add_argument("--limit_n", type=int, default=0)
    p.add_argument("--qb", type=int, default=2000)
    p.add_argument("--bb", type=int, default=10000)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.gpu:
        if torch is None or not torch.cuda.is_available():
            raise RuntimeError("PyTorch CUDA is not available, cannot run GPU path")
        ids_path, dists_path = compute_exact_nn_gpu(args.base, args.out_dir, limit_n=args.limit_n, qb=args.qb, bb=args.bb, device=args.device)
    else:
        ids_path, dists_path = compute_exact_nn(args.base, args.out_dir, threads=args.threads, limit_n=args.limit_n, qb=args.qb, bb=args.bb)
    print(ids_path)
    print(dists_path)

if __name__ == "__main__":
    main()
