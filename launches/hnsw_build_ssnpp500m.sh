TIMESTAMP=$(date +%Y%m%d%H%M%S)
LOG_FILE="/home/xuyifei/projects/bi_index/log/hnsw/ssnpp500m_build_${TIMESTAMP}.log"
ERR_FILE="/home/xuyifei/projects/bi_index/log/hnsw/ssnpp500m_build_${TIMESTAMP}.err.log"

python /home/xuyifei/projects/bi_index/benchmark-python/bm_faiss.py build \
    --base_path /data1/xuyifei/ann_data/ssnpp500m/ssnpp500m_base.u8bin \
    --index_path /data1/xuyifei/ann_data/faiss/ssnpp500m/index.faiss \
    --dtype uint8 \
    --distance l2 \
    --M 40 \
    --threads 32 \
    --chunk_size 200000 \
    --n 500000000 \
    2> >(tee "$ERR_FILE" >&2) | tee "$LOG_FILE"