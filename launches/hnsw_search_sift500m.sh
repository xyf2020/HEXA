TIMESTAMP=$(date +%Y%m%d%H%M%S)
LOG_FILE="/home/xuyifei/projects/bi_index/log/hnsw/sift500m_search_${TIMESTAMP}.log"
ERR_FILE="/home/xuyifei/projects/bi_index/log/hnsw/sift500m_search_${TIMESTAMP}.err.log"

python /home/xuyifei/projects/bi_index/benchmark-python/bm_faiss.py search \
    --query_path /data1/xuyifei/ann_data/sift500m/query.public.10K.u8bin \
    --gt_path /data1/xuyifei/ann_data/sift500m/gt.10K.bin \
    --index_path /data1/xuyifei/ann_data/faiss/sift500m/index.faiss \
    --dtype uint8 \
    --distance l2 \
    --threads 32 \
    --k_ef '1:1,1:3,1:5,1:7,1:10,1:20,1:30,1:50,1:75,1:100,1:125,1:150,1:200,1:300,1:400,1:500,10:2,10:3,10:5,10:7,10:10,10:30,10:50,10:70,10:100,10:125,10:150,10:200,10:300,10:400,10:500,10:600,10:800' \
    2> >(tee -a "$ERR_FILE" >&2) | tee -a "$LOG_FILE"
