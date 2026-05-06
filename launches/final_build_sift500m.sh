TIMESTAMP=$(date +%Y%m%d%H%M%S)
LOG_FILE="/home/xuyifei/projects/bi_index/log/final/sift500m_build_${TIMESTAMP}.log"
ERR_FILE="/home/xuyifei/projects/bi_index/log/final/sift500m_build_${TIMESTAMP}.err.log"

/home/xuyifei/projects/bi_index/cmake-build-release/src/final_build build \
    --data /data1/xuyifei/ann_data/sift1b/base.1B.u8bin \
    --index /data1/xuyifei/ann_data/bi_index_data/final_sift500m/index1.bin \
    --vec-type uint8 \
    --dist-type l2 \
    --n-graph 180 \
    --ele-per-postlist 20000 \
    --out-degree 60 \
    --dev-list 0,1,2,3 \
    --limit-n 500000000 \
    2> >(tee "$ERR_FILE" >&2) | tee "$LOG_FILE"