import numpy as np

def read_bin_header(path):
    with open(path, 'rb') as f:
        h = np.frombuffer(f.read(8), dtype=np.int32)
    return int(h[0]), int(h[1])

def memmap_vectors(path, n, d, dtype):
    return np.memmap(path, dtype=dtype, mode='r', offset=8, shape=(n, d))

def read_groundtruth(path):
    with open(path, 'rb') as f:
        h = np.frombuffer(f.read(8), dtype=np.int32)
        nq, k = int(h[0]), int(h[1])
        ids = np.frombuffer(f.read(nq * k * 4), dtype=np.int32).reshape(nq, k)
    return nq, k, ids

def compute_norms_float(arr):
    return (arr * arr).sum(axis=1, dtype=np.float32)

def compute_norms_int(arr):
    a = arr.astype(np.int32, copy=False)
    return (a * a).sum(axis=1, dtype=np.int32)

def verify_gt(base_path, query_path, gt_path, dtype='float', dist='l2', topk=100, q_batch=32):
    n, d = read_bin_header(base_path)
    nq_q, d_q = read_bin_header(query_path)
    nq_gt, k_gt, gt_ids = read_groundtruth(gt_path)
    assert d == d_q and nq_q == nq_gt and k_gt == topk
    if dtype == 'float':
        base = memmap_vectors(base_path, n, d, np.float32)
        query = memmap_vectors(query_path, nq_q, d, np.float32)
        y2 = compute_norms_float(base)
        x2 = compute_norms_float(query)
        for qs in range(0, nq_q, q_batch):
            qe = min(qs + q_batch, nq_q)
            Q = query[qs:qe]
            dots = base.dot(Q.T)
            for i, qid in enumerate(range(qs, qe)):
                dist_row = y2 + x2[qid] - 2.0 * dots[:, i]
                idx = np.argpartition(dist_row, topk)[:topk]
                ord = np.argsort(dist_row[idx], kind='stable')
                pred = idx[ord]
                if not np.array_equal(pred.astype(np.int32), gt_ids[qid]):
                    return False, qid, pred.astype(np.int32), gt_ids[qid]
        return True, None, None, None
    elif dtype in ('int8', 'uint8'):
        dt = np.int8 if dtype == 'int8' else np.uint8
        base = memmap_vectors(base_path, n, d, dt)
        query = memmap_vectors(query_path, nq_q, d, dt)
        y2 = compute_norms_int(base)
        x2 = compute_norms_int(query)
        B = base.astype(np.int32, copy=False)
        for qs in range(0, nq_q, q_batch):
            qe = min(qs + q_batch, nq_q)
            Q = query[qs:qe].astype(np.int32, copy=False)
            dots = B.dot(Q.T)
            for i, qid in enumerate(range(qs, qe)):
                dist_row = y2 + x2[qid] - 2 * dots[:, i]
                idx = np.argpartition(dist_row, topk)[:topk]
                ord = np.argsort(dist_row[idx], kind='stable')
                pred = idx[ord]
                if not np.array_equal(pred.astype(np.int32), gt_ids[qid]):
                    return False, qid, pred.astype(np.int32), gt_ids[qid]
        return True, None, None, None
    else:
        raise ValueError('dtype must be float|int8|uint8')

if __name__ == '__main__':
    ok, qid, pred, gt = verify_gt(
        base_path='/home/xuyifei/ann_data/sift1m/base.fbin',
        query_path='/home/xuyifei/ann_data/sift1m/sift1m_query.fbin',
        gt_path='/home/xuyifei/ann_data/sift1m/sift1m_groundtruth.ibin',
        dtype='float',
        dist='l2',
        topk=100,
        q_batch=32
    )
    if ok:
        print('groundtruth verified: all queries match')
    else:
        print('groundtruth mismatch at query', qid)
        print('pred ids:', pred.tolist())
        print('gt ids:', gt.tolist())