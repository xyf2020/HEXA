TIMESTAMP=$(date +%Y%m%d%H%M%S)
LOG_FILE="/home/xuyifei/projects/bi_index/log/hnsw/sift100m_build_${TIMESTAMP}.log"
ERR_FILE="/home/xuyifei/projects/bi_index/log/hnsw/sift100m_build_${TIMESTAMP}.err.log"

python /home/xuyifei/projects/bi_index/benchmark-python/bm_faiss.py build \
    --base_path /data1/xuyifei/ann_data/sift100m/base.fbin \
    --index_path /data1/xuyifei/ann_data/faiss/sift100m/index.faiss \
    --dtype float32 \
    --distance l2 \
    --M 40 \
    --threads 32 \
    --chunk_size 200000 \
    2> >(tee "$ERR_FILE" >&2) | tee "$LOG_FILE"