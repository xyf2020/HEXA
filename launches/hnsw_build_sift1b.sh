python /home/xuyifei/projects/bi_index/benchmark-python/bm_faiss.py build \
    --base_path /home/xuyifei/ann_data/sift1b/bigann_base.bin \
    --index_path /data1/xuyifei/ann_data/faiss/sift1b/index.faiss \
    --dtype uint8 \
    --distance l2 \
    --M 48 \
    --chunk_size 200000