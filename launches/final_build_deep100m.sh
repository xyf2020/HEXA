TIMESTAMP=$(date +%Y%m%d%H%M%S)
LOG_FILE="/home/xuyifei/projects/bi_index/log/final/deep100m_build_${TIMESTAMP}.log"
ERR_FILE="/home/xuyifei/projects/bi_index/log/final/deep100m_build_${TIMESTAMP}.err.log"


 /home/xuyifei/projects/bi_index/cmake-build-release/src/final_build build \
     --data /data1/xuyifei/ann_data/deep500m/deep500m_base.bin \
     --index /data1/xuyifei/ann_data/bi_index_data/final_deep100m/index1.bin \
     --vec-type float \
     --dist-type l2 \
     --n-graph 40 \
     --ele-per-postlist 50000 \
     --out-degree 64 \
     --dev-list 0,1,2,3 \
     --limit-n 100000000 \
     2> >(tee "$ERR_FILE" >&2) | tee "$LOG_FILE"