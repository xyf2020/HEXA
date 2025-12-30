TIMESTAMP=$(date +%Y%m%d%H%M%S)
LOG_FILE="/home/xuyifei/projects/bi_index/log/final/sift100m_build_gpus_${TIMESTAMP}.log"
ERR_FILE="/home/xuyifei/projects/bi_index/log/final/sift100m_build_gpus_${TIMESTAMP}.err.log"

/home/xuyifei/projects/bi_index/cmake-build-release/src/final_build build \
    --data /data1/xuyifei/ann_data/sift100m/base.fbin \
    --index /data1/xuyifei/ann_data/bi_index_data/final_sift100m/index2.bin \
    --vec-type float \
    --dist-type l2 \
    --n-graph 80 \
    --ele-per-postlist 50000 \
    --out-degree 64 \
    --dev-list 0 \
    2> >(tee "$ERR_FILE" >&2) | tee "$LOG_FILE"

/home/xuyifei/projects/bi_index/cmake-build-release/src/final_build build \
    --data /data1/xuyifei/ann_data/sift100m/base.fbin \
    --index /data1/xuyifei/ann_data/bi_index_data/final_sift100m/index2.bin \
    --vec-type float \
    --dist-type l2 \
    --n-graph 80 \
    --ele-per-postlist 50000 \
    --out-degree 64 \
    --dev-list 0,1 \
    2> >(tee "$ERR_FILE" >&2) | tee "$LOG_FILE"

/home/xuyifei/projects/bi_index/cmake-build-release/src/final_build build \
    --data /data1/xuyifei/ann_data/sift100m/base.fbin \
    --index /data1/xuyifei/ann_data/bi_index_data/final_sift100m/index2.bin \
    --vec-type float \
    --dist-type l2 \
    --n-graph 80 \
    --ele-per-postlist 50000 \
    --out-degree 64 \
    --dev-list 0,1,2 \
    2> >(tee "$ERR_FILE" >&2) | tee "$LOG_FILE"

/home/xuyifei/projects/bi_index/cmake-build-release/src/final_build build \
    --data /data1/xuyifei/ann_data/sift100m/base.fbin \
    --index /data1/xuyifei/ann_data/bi_index_data/final_sift100m/index2.bin \
    --vec-type float \
    --dist-type l2 \
    --n-graph 80 \
    --ele-per-postlist 50000 \
    --out-degree 64 \
    --dev-list 0,1,2,3 \
    2> >(tee "$ERR_FILE" >&2) | tee "$LOG_FILE"