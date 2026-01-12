TIMESTAMP=$(date +%Y%m%d%H%M%S)
LOG_FILE="/home/xuyifei/projects/bi_index/log/final/sift100m_search_${TIMESTAMP}.log"
ERR_FILE="/home/xuyifei/projects/bi_index/log/final/sift100m_search_${TIMESTAMP}.err.log"

echo -e "searching using original index: \n" | tee -a "$LOG_FILE"

/home/xuyifei/projects/bi_index/cmake-build-release/src/final_build search \
    --data /data1/xuyifei/ann_data/sift100m/base.fbin \
    --index /data1/xuyifei/ann_data/bi_index_data/final_sift100m/index1.bin \
    --query /data1/xuyifei/ann_data/sift100m/query.fbin \
    --gt /data1/xuyifei/ann_data/sift100m/groundtruth.ibin \
    --vec-type float \
    --dist-type l2 \
    --triple 10,200,16,4 \
    --triple 10,20,2,3\
    --triple 10,20,3,3\
    --triple 10,30,4,4\
    --triple 10,40,5,4\
    --triple 10,70,8,5\
    --triple 10,100,10,6\
    --triple 10,200,16,7\
    --triple 10,400,16,8\
    2> >(tee -a "$ERR_FILE" >&2) | tee -a "$LOG_FILE"

# /home/xuyifei/projects/bi_index/cmake-build-release/src/final_build search \
#     --data /data1/xuyifei/ann_data/sift100m/base.fbin \
#     --index /data1/xuyifei/ann_data/bi_index_data/final_sift100m/index1_cmp.bin \
#     --query /data1/xuyifei/ann_data/sift100m/query.fbin \
#     --gt /data1/xuyifei/ann_data/sift100m/groundtruth.ibin \
#     --vec-type float \
#     --dist-type l2 \
#     --triple 1,5,3 \
#     --triple 1,5,3 \
#     --triple 1,10,5 \
#     --triple 1,20,5 