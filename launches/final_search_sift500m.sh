TIMESTAMP=$(date +%Y%m%d%H%M%S)
LOG_FILE="/home/xuyifei/projects/bi_index/log/final/sift500m_search_${TIMESTAMP}.log"
ERR_FILE="/home/xuyifei/projects/bi_index/log/final/sift500m_search_${TIMESTAMP}.err.log"

echo -e "searching using original index: \n" | tee -a "$LOG_FILE"


# /home/xuyifei/projects/bi_index/cmake-build-release/src/final_build search \
#     --data /data1/xuyifei/ann_data/sift500m/base.500m.u8bin \
#     --index /data1/xuyifei/ann_data/bi_index_data/final_sift500m/index1.bin \
#     --query /data1/xuyifei/ann_data/sift1b/query.public.10K.u8bin \
#     --gt /data1/xuyifei/ann_data/sift500m/GT.bin \
#     --vec-type uint8 \
#     --dist-type l2 \
#     --triple 100,100,3,8 \
#     --triple 100,150,5,10\
#     --triple 100,200,6,12\
#     --triple 100,400,8,12\
#     --triple 100,600,12,16\
#     --triple 100,1300,19,16\
#     2> >(tee -a "$ERR_FILE" >&2) | tee -a "$LOG_FILE"

# /home/xuyifei/projects/bi_index/cmake-build-release/src/final_build search \
#     --data /data1/xuyifei/ann_data/sift500m/base.500m.u8bin \
#     --index /data1/xuyifei/ann_data/bi_index_data/final_sift500m/index1.bin \
#     --query /data1/xuyifei/ann_data/sift1b/query.public.10K.u8bin \
#     --gt /data1/xuyifei/ann_data/sift500m/GT.bin \
#     --vec-type uint8 \
#     --dist-type l2 \
#     --triple 1,7,3,14 \
#     --triple 1,7,4,16\
#     --triple 1,10,6,20\
#     --triple 1,100,7,20\
#     --triple 1,300,8,20\
#     --triple 1,500,16,20\
#     2> >(tee -a "$ERR_FILE" >&2) | tee -a "$LOG_FILE"

/home/xuyifei/projects/bi_index/cmake-build-release/src/final_build search \
    --data /data1/xuyifei/ann_data/sift500m/base.500m.u8bin \
    --index /data1/xuyifei/ann_data/bi_index_data/final_sift500m/index1.bin \
    --query /data1/xuyifei/ann_data/sift500m/query.public.10K.u8bin \
    --gt /data1/xuyifei/ann_data/sift500m/gt.10K.bin \
    --vec-type uint8 \
    --dist-type l2 \
    --triple 1,7,3,14 \
    --triple 1,7,4,16\
    --triple 1,10,6,20\
    --triple 1,100,7,20\
    --triple 1,300,8,20\
    --triple 1,500,16,20\
    --triple 10,50,6,6 \
    --triple 10,80,6,8 \
    --triple 10,130,6,10\
    --triple 10,250,9,16\
    --triple 10,350,12,20\
    --triple 10,800,26,28\
    2> >(tee -a "$ERR_FILE" >&2) | tee -a "$LOG_FILE"

# /home/xuyifei/projects/bi_index/cmake-build-release/src/final_build search \
#     --data /data1/xuyifei/ann_data/sift500m/base.500m.u8bin \
#     --index /data1/xuyifei/ann_data/bi_index_data/final_sift500m/index1.bin \
#     --query /data1/xuyifei/ann_data/sift500m/query.public.10K.u8bin \
#     --gt /data1/xuyifei/ann_data/sift500m/gt.10K.bin \
#     --vec-type uint8 \
#     --dist-type l2 \
#     --triple 1,30,4,8 \
#     --triple 1,50,4,8\
#     --triple 1,80,5,10\
#     --triple 1,160,8,14\
#     --triple 1,250,10,18\
#     --triple 1,450,18,28\
#     2> >(tee -a "$ERR_FILE" >&2) | tee -a "$LOG_FILE"