TIMESTAMP=$(date +%Y%m%d%H%M%S)
LOG_FILE="/home/xuyifei/projects/bi_index/log/final/deep500m_route_${TIMESTAMP}.log"
ERR_FILE="/home/xuyifei/projects/bi_index/log/final/deep500m_route_${TIMESTAMP}.err.log"

echo -e "route analysis for deep500m: \n" | tee -a "$LOG_FILE"

/home/xuyifei/projects/bi_index/cmake-build-release/src/router_analysis \
    --data /data1/xuyifei/ann_data/deep500m/deep500m_base.bin \
    --index /data1/xuyifei/ann_data/bi_index_data/final_deep500m/index1.bin \
    --query /data1/xuyifei/ann_data/deep500m/query.public.10K.fbin \
    --gt /data1/xuyifei/ann_data/deep500m/groundtruth_distance.bin \
    --k 1 \
    --vec-type float \
    --dist-type l2 \
    --triple 5,2,5 \
    --triple 30,4,6 \
    --triple 40,4,6 \
    --triple 80,4,9 \
    --triple 150,8,14 \
    --triple 300,12,16 \
    --triple 1000,18,18 \
    2> >(tee -a "$ERR_FILE" >&2) | tee -a "$LOG_FILE"

/home/xuyifei/projects/bi_index/cmake-build-release/src/router_analysis \
    --data /data1/xuyifei/ann_data/deep500m/deep500m_base.bin \
    --index /data1/xuyifei/ann_data/bi_index_data/final_deep500m/index1.bin \
    --query /data1/xuyifei/ann_data/deep500m/query.public.10K.fbin \
    --gt /data1/xuyifei/ann_data/deep500m/groundtruth_distance.bin \
    --k 10 \
    --vec-type float \
    --dist-type l2 \
    --triple 80,4,3 \
    --triple 80,6,5 \
    --triple 150,8,5 \
    --triple 300,10,8 \
    --triple 500,14,12 \
    --triple 1250,30,18 \
    2> >(tee -a "$ERR_FILE" >&2) | tee -a "$LOG_FILE"
