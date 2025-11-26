python /home/xuyifei/projects/bi_index/benchmark-python/bm_faiss.py build \
    --base_path /data1/xuyifei/ann_data/sift1m/base_uint8.bin \
    --index_path /data1/xuyifei/ann_data/faiss/sift1m/index.faiss \
    --dtype uint8 \
    --distance l2 \
    --M 32 \
    --chunk_size 100000