TIMESTAMP=$(date +%Y%m%d%H%M%S)
LOG_FILE="/home/xuyifei/projects/bi_index/log/final/spacev1b_build_${TIMESTAMP}.log"
ERR_FILE="/home/xuyifei/projects/bi_index/log/final/spacev1b_build_${TIMESTAMP}.err.log"

/home/xuyifei/projects/bi_index/cmake-build-release/src/final_build build \
    --data /data1/xuyifei/ann_data/spacev1b/spacev1b_base.i8bin \
    --index /data1/xuyifei/ann_data/bi_index_data/final_spacev1b/index1.bin \
    --vec-type int8 \
    --dist-type l2 \
    --n-graph 400 \
    --ele-per-postlist 50000 \
    --out-degree 64 \
    --dev-list 0,1,2,3 \
    2> >(tee "$ERR_FILE" >&2) | tee "$LOG_FILE"


#build postlist done!, time cost: 2560.168357 s
#total 9826 postlists
#build index took: 2707.280806 s
#total average out_degree: 30.5583
#save index done, file size: 121.29GB
#save index done! 408.097236 s