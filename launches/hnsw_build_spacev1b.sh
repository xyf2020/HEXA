TIMESTAMP=$(date +%Y%m%d%H%M%S)
LOG_FILE="/home/xuyifei/projects/bi_index/log/hnsw/spacev1b_build_${TIMESTAMP}.log"
ERR_FILE="/home/xuyifei/projects/bi_index/log/hnsw/spacev1b_build_${TIMESTAMP}.err.log"

python /home/xuyifei/projects/bi_index/benchmark-python/bm_faiss.py build \
    --base_path /data1/xuyifei/ann_data/spacev1b/spacev1b_base.i8bin \
    --index_path /data1/xuyifei/ann_data/faiss/spacev1b/index.faiss \
    --dtype int8 \
    --distance l2 \
    --M 36 \
    --chunk_size 100000 \
    2> >(tee "$ERR_FILE" >&2) | tee "$LOG_FILE"