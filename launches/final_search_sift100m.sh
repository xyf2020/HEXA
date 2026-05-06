TIMESTAMP=$(date +%Y%m%d%H%M%S)
LOG_FILE="/home/xuyifei/projects/bi_index/log/final/sift100m_search_${TIMESTAMP}.log"
ERR_FILE="/home/xuyifei/projects/bi_index/log/final/sift100m_search_${TIMESTAMP}.err.log"

echo -e "searching using original index: \n" | tee -a "$LOG_FILE"

# /home/xuyifei/projects/bi_index/cmake-build-release/src/final_build search \
#     --data /data1/xuyifei/ann_data/sift100m/base.fbin \
#     --index /data1/xuyifei/ann_data/bi_index_data/final_sift100m/index1_sparse.bin \
#     --query /data1/xuyifei/ann_data/sift100m/query.fbin \
#     --gt /data1/xuyifei/ann_data/sift100m/groundtruth.ibin \
#     --vec-type float \
#     --dist-type l2 \
#     --triple 10,200,16,5 \
#     --triple 10,10,3,4\
#     --triple 10,20,3,5\
#     --triple 10,30,4,6\
#     --triple 10,30,5,10\
#     --triple 10,100,7,12\
#     --triple 10,200,8,14\
#     --triple 10,500,14,16\
#     2> >(tee -a "$ERR_FILE" >&2) | tee -a "$LOG_FILE"


# /home/xuyifei/projects/bi_index/cmake-build-release/src/final_build search \
#     --data /data1/xuyifei/ann_data/sift100m/base.fbin \
#     --index /data1/xuyifei/ann_data/bi_index_data/final_sift100m/index1_sparse.bin \
#     --query /data1/xuyifei/ann_data/sift100m/query.fbin \
#     --gt /data1/xuyifei/ann_data/sift100m/groundtruth.ibin \
#     --vec-type float \
#     --dist-type l2 \
#     --triple 1,10,4,5 \
#     --triple 1,3,2,2\
#     --triple 1,5,2,2\
#     --triple 1,5,2,3\
#     --triple 1,5,2,4\
#     --triple 1,7,2,5\
#     2> >(tee -a "$ERR_FILE" >&2) | tee -a "$LOG_FILE"

/home/xuyifei/projects/bi_index/cmake-build-release/src/final_build search \
    --data /data1/xuyifei/ann_data/sift100m/base.fbin \
    --index /data1/xuyifei/ann_data/bi_index_data/final_sift100m/index1_sparse.bin \
    --query /data1/xuyifei/ann_data/sift100m/query.fbin \
    --gt /data1/xuyifei/ann_data/sift100m/groundtruth.ibin \
    --vec-type float \
    --dist-type l2 \
    --triple 100,200,4,5 \
    --triple 100,300,3,4\
    --triple 100,300,5,6\
    --triple 100,400,8,12\
    --triple 100,600,12,16\
    --triple 100,1300,20,16\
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