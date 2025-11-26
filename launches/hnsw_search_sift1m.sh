python /home/xuyifei/projects/bi_index/benchmark-python/bm_faiss.py search \
    --query_path /data1/xuyifei/ann_data/sift1m/sift1m_query.fbin \
    --gt_path /data1/xuyifei/ann_data/sift1m/sift1m_groundtruth.ibin \
    --index_path /data1/xuyifei/ann_data/faiss/sift1m/index.faiss \
    --dtype float32 \
    --distance l2