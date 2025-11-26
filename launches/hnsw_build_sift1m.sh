python /home/xuyifei/projects/bi_index/benchmark-python/bm_faiss.py build \
    --base_path /data1/xuyifei/ann_data/sift1m/base.fbin \
    --index_path /data1/xuyifei/ann_data/faiss/sift1m/index.faiss \
    --dtype float32 \
    --distance l2 \
    --M 32 \
    --chunk_size 100000