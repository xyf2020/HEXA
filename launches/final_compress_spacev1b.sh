TIMESTAMP=$(date +%Y%m%d%H%M%S)
LOG_FILE="/home/xuyifei/projects/bi_index/log/final/spacev1b_compress_${TIMESTAMP}.log"
ERR_FILE="/home/xuyifei/projects/bi_index/log/final/spacev1b_compress_${TIMESTAMP}.err.log"

/home/xuyifei/projects/bi_index/cmake-build-release/src/final_build compress \
    --index /data1/xuyifei/ann_data/bi_index_data/final_spacev1b/index1.bin \
    --out /data1/xuyifei/ann_data/bi_index_data/final_spacev1b/index1_cmp.bin \
    --dev-list 0,1,2,3 \
    2> >(tee "$ERR_FILE" >&2) | tee "$LOG_FILE"