TIMESTAMP=$(date +%Y%m%d%H%M%S)
LOG_FILE="/home/xuyifei/projects/bi_index/log/hnsw/sift100m_search_${TIMESTAMP}.log"
ERR_FILE="/home/xuyifei/projects/bi_index/log/hnsw/sift100m_search_${TIMESTAMP}.err.log"

python /home/xuyifei/projects/bi_index/benchmark-python/bm_faiss.py search \
    --query_path /data1/xuyifei/ann_data/sift100m/query.fbin \
    --gt_path /data1/xuyifei/ann_data/sift100m/groundtruth.ibin \
    --index_path /home/xuyifei/ann_data/faiss/sift100m/index.faiss \
    --dtype float32 \
    --distance l2 \
    --threads 32 \
    --k_ef '10:3, 10:3,10:5,10:7,10:10,10:30,10:50,10:70,10:100,10:125,10:150,10:200,10:300,10:400' \
    2> >(tee -a "$ERR_FILE" >&2) | tee -a "$LOG_FILE"
