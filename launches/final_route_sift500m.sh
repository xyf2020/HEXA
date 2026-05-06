TIMESTAMP=$(date +%Y%m%d%H%M%S)
LOG_FILE="/home/xuyifei/projects/bi_index/log/final/sift500m_route_${TIMESTAMP}.log"
ERR_FILE="/home/xuyifei/projects/bi_index/log/final/sift500m_route_${TIMESTAMP}.err.log"

echo -e "route analysis for sift500m: \n" | tee -a "$LOG_FILE"

/home/xuyifei/projects/bi_index/cmake-build-release/src/router_analysis \
    --data /data1/xuyifei/ann_data/sift500m/base.500m.u8bin \
    --index /data1/xuyifei/ann_data/bi_index_data/final_sift500m/index1.bin \
    --query /data1/xuyifei/ann_data/sift500m/query.public.10K.u8bin \
    --gt /data1/xuyifei/ann_data/sift500m/gt.10K.bin \
    --k 1 \
    --vec-type uint8 \
    --dist-type l2 \
    --triple 7,3,14 \
    --triple 7,4,16 \
    --triple 10,6,20 \
    --triple 100,7,20 \
    --triple 300,8,20 \
    --triple 500,16,20 \
    2> >(tee -a "$ERR_FILE" >&2) | tee -a "$LOG_FILE"

/home/xuyifei/projects/bi_index/cmake-build-release/src/router_analysis \
    --data /data1/xuyifei/ann_data/sift500m/base.500m.u8bin \
    --index /data1/xuyifei/ann_data/bi_index_data/final_sift500m/index1.bin \
    --query /data1/xuyifei/ann_data/sift500m/query.public.10K.u8bin \
    --gt /data1/xuyifei/ann_data/sift500m/gt.10K.bin \
    --k 10 \
    --vec-type uint8 \
    --dist-type l2 \
    --triple 50,6,6 \
    --triple 80,6,8 \
    --triple 130,6,10 \
    --triple 250,9,16 \
    --triple 350,12,20 \
    --triple 800,26,28 \
    2> >(tee -a "$ERR_FILE" >&2) | tee -a "$LOG_FILE"
