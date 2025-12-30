TIMESTAMP=$(date +%Y%m%d%H%M%S)
LOG_FILE="/home/xuyifei/projects/bi_index/log/hnsw/deep500m_search_${TIMESTAMP}.log"
ERR_FILE="/home/xuyifei/projects/bi_index/log/hnsw/deep500m_search_${TIMESTAMP}.err.log"


python /home/xuyifei/projects/bi_index/benchmark-python/bm_faiss.py search \
    --query_path /data1/xuyifei/ann_data/deep500m/query.public.10K.fbin \
    --gt_path /data1/xuyifei/ann_data/deep500m/groundtruth_distance.bin \
    --index_path /home/xuyifei/ann_data/faiss/deep500m/index.faiss \
    --dtype float32 \
    --distance l2 \
    --threads 32 \
    --k_ef '1:2,1:3,1:5,1:10,1:20,1:40, 1:60, 1:80, 1:100, 1:150, 1:200, 10:3,10:5,10:7,10:10,10:30,10:50,10:70,10:100,10:150,10:200,10:300,10:400, 100:10,100:20,100:30,100:50,100:100,100:150,100:200,100:300,100:400,100:500,100:600,100:700,100:800' \
    2> >(tee -a "$ERR_FILE" >&2) | tee -a "$LOG_FILE"
