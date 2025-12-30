import numpy as np
import os
from tqdm import tqdm
import multiprocessing as mp

baseFilename="/data1/xuyifei/ann_data/ssnpp500m/ssnpp500m_base.u8bin"
queryFilename="/data1/xuyifei/ann_data/ssnpp500m/ssnpp500m_query10k.bin"
gtFilename="/data1/xuyifei/ann_data/ssnpp500m/ssnpp500m_10k_groundtruth.bin"
gtDistFilename="/data1/xuyifei/ann_data/ssnpp500m/ssnpp500m_10k_groundtruth_distance.bin"
dist_type="l2"
vec_type="uint8"

def read_header(path):
    with open(path, "rb") as f:
        n = np.frombuffer(f.read(4), dtype=np.uint32)[0]
        d = np.frombuffer(f.read(4), dtype=np.int32)[0]
    return int(n), int(d)

def memmap_vectors(path, dtype):
    n, d = read_header(path)
    mm = np.memmap(path, dtype=dtype, mode="r", offset=8, shape=(n, d))
    return mm, n, d

def read_gt_ids(path):
    with open(path, "rb") as f:
        h = np.frombuffer(f.read(8), dtype=np.int32)
        nq, k = int(h[0]), int(h[1])
        buf = f.read(nq * k * 4)
        ids = np.frombuffer(buf, dtype=np.int32).reshape(nq, k)
    return nq, k, ids

def write_gt_with_dists(path, nq, k, ids, dists, dist_dtype):
    with open(path, "wb") as f:
        f.write(np.int32(nq).tobytes())
        f.write(np.int32(k).tobytes())
        f.write(np.asarray(ids, dtype=np.int32).tobytes())
        f.write(np.asarray(dists, dtype=dist_dtype).tobytes())

G_Q_MM=None
G_B_MM=None
G_VEC_TYPE=None
G_DIST_TYPE=None

def init_worker(base_path, query_path, dtype, vec_type_s, dist_type_s):
    global G_Q_MM, G_B_MM, G_VEC_TYPE, G_DIST_TYPE
    qn, qd = read_header(query_path)
    bn, bd = read_header(base_path)
    G_Q_MM = np.memmap(query_path, dtype=dtype, mode="r", offset=8, shape=(qn, qd))
    G_B_MM = np.memmap(base_path, dtype=dtype, mode="r", offset=8, shape=(bn, bd))
    G_VEC_TYPE = vec_type_s
    G_DIST_TYPE = dist_type_s

def compute_one(args):
    i, ids = args
    if G_VEC_TYPE == "float":
        x = np.asarray(G_B_MM[ids], dtype=np.float32)
        q = np.asarray(G_Q_MM[i], dtype=np.float32)
        if G_DIST_TYPE == "l2":
            d = x - q
            di = np.einsum("ij,ij->i", d, d)
        else:
            di = x @ q
        return i, di.astype(np.float32, copy=False)
    else:
        x = np.asarray(G_B_MM[ids], dtype=np.int32)
        q = np.asarray(G_Q_MM[i], dtype=np.int32)
        if G_DIST_TYPE == "l2":
            d = x - q
            di = np.einsum("ij,ij->i", d, d).astype(np.int32)
        else:
            di = (x @ q).astype(np.int32)
        return i, di.astype(np.int32, copy=False)

def main():
    if not os.path.exists(baseFilename):
        raise FileNotFoundError(baseFilename)
    if not os.path.exists(queryFilename):
        raise FileNotFoundError(queryFilename)
    if not os.path.exists(gtFilename):
        raise FileNotFoundError(gtFilename)
    dtype_map = {"float": np.float32, "uint8": np.uint8, "int8": np.int8}
    if vec_type not in dtype_map:
        raise ValueError("vec_type must be float|uint8|int8")
    q_mm, nq, dq = memmap_vectors(queryFilename, dtype_map[vec_type])
    b_mm, nb, db = memmap_vectors(baseFilename, dtype_map[vec_type])
    if dq != db:
        raise ValueError("dim mismatch")
    g_nq, k, gt_ids = read_gt_ids(gtFilename)
    if g_nq != nq:
        raise ValueError("query size mismatch")
    if np.max(gt_ids) >= nb or np.min(gt_ids) < 0:
        raise ValueError("groundtruth contains out-of-range base id")
    if dist_type not in ("l2", "inner_product"):
        raise ValueError("dist_type must be l2|inner_product")
    if vec_type == "float":
        dist_dtype = np.float32
    else:
        dist_dtype = np.int32
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    all_dists = np.empty((nq, k), dtype=dist_dtype)
    max_workers = min(24, os.cpu_count() or 1)
    with mp.get_context("spawn").Pool(processes=max_workers, initializer=init_worker, initargs=(baseFilename, queryFilename, dtype_map[vec_type], vec_type, dist_type)) as pool:
        for i, di in tqdm(pool.imap_unordered(compute_one, ((i, gt_ids[i]) for i in range(nq)), chunksize=8), total=nq):
            all_dists[i] = di
    nd=0
    nd10=0
    for d in all_dists:
        if d[0]==d[1]:
            nd+=1
        if d[9]==d[10]:
            nd10+=1
        for j in range(k-1):
            if d[j]>d[j+1]:
                print("unsorted")

    print("duplicate on top-1:", nd)
    print("duplicate on top-10:", nd10)
    write_gt_with_dists(gtDistFilename, nq, k, gt_ids, all_dists, dist_dtype)
    print("nq:", nq)
    print("k:", k)
    print("vec_type:", vec_type)
    print("dist_type:", dist_type)
    print("out:", gtDistFilename)

if __name__ == "__main__":
    main()
