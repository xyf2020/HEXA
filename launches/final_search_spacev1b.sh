TIMESTAMP=$(date +%Y%m%d%H%M%S)
LOG_FILE="/home/xuyifei/projects/bi_index/log/final/spacev1b_search_${TIMESTAMP}.log"
ERR_FILE="/home/xuyifei/projects/bi_index/log/final/spacev1b_search_${TIMESTAMP}.err.log"

echo -e "searching using original index: \n" | tee -a "$LOG_FILE"

/home/xuyifei/projects/bi_index/cmake-build-release/src/final_build search \
   --data /data1/xuyifei/ann_data/spacev1b/spacev1b_base.i8bin \
   --index /data1/xuyifei/ann_data/bi_index_data/final_spacev1b/index1.bin \
   --query /data1/xuyifei/ann_data/spacev1b/query.i8bin \
   --gt /data1/xuyifei/ann_data/spacev1b/spacev1b_groundtruth_distance.bin \
   --vec-type int8 \
   --dist-type l2 \
    --triple 1,5,2 \
   --triple 1,5,3 \
    --triple 1,10,3 \
   --triple 1,10,5 \
   --triple 1,10,5 \
   --triple 1,20,10 \
   --triple 1,30,10 \
   --triple 1,50,10 \
   --triple 1,100,2 \
   --triple 1,100,5 \
   --triple 1,100,10 \
   --triple 1,100,20 \
   --triple 1,200,20 \
   --triple 1,400,20 \
   --triple 1,600,20 \
   --triple 1,800,20 \
   --triple 1,1000,20 \
   --triple 1,600,25 \
   --triple 1,800,25 \
   --triple 1,1000,25 \
   --triple 1,600,30 \
   --triple 1,800,30 \
   --triple 1,1000,30 \
   --triple 1,600,35 \
   --triple 1,800,35 \
   --triple 1,1000,35 \
   --triple 1,800,45 \
   --triple 1,1000,45 \
   --triple 1,800,60 \
   --triple 1,1000,60 \
   --triple 1,1000,80 \
   --triple 1,2000,80 \
   --triple 1,3000,80 \
   --triple 1,3000,100 \
   --triple 1,4000,100 \
   --triple 1,5000,100 \
   --triple 1,5000,125 \
   --triple 10,10,2 \
   --triple 10,10,3 \
   --triple 10,10,5 \
   --triple 10,20,10 \
   --triple 10,30,10 \
   --triple 10,50,10 \
   --triple 10,100,10 \
   --triple 10,100,20 \
   --triple 10,200,20 \
   --triple 10,600,20 \
   --triple 10,400,25 \
   --triple 10,800,25 \
   --triple 10,400,30 \
   --triple 10,600,30 \
   --triple 10,800,30 \
   --triple 10,1000,30 \
   --triple 10,600,35 \
   --triple 10,1000,35 \
   --triple 10,1000,50 \
   --triple 10,1500,50 \
   --triple 10,800,60 \
   --triple 10,1000,60 \
   --triple 10,1000,80 \
   --triple 10,2000,80 \
   --triple 10,3000,100 \
   --triple 10,4000,100 \
   --triple 10,5000,100 \
   --triple 10,5000,125 \
   --triple 10,6000,125 \
   --triple 100,100,10 \
   --triple 100,200,10 \
   --triple 100,200,15 \
   --triple 100,400,15 \
   --triple 100,600,15 \
   --triple 100,200,20 \
   --triple 100,400,20 \
   --triple 100,600,20 \
   --triple 100,400,25 \
   --triple 100,800,25 \
   --triple 100,400,30 \
   --triple 100,600,30 \
   --triple 100,800,30 \
   --triple 100,1000,30 \
   --triple 100,600,40 \
   --triple 100,800,40 \
   --triple 100,1000,40 \
   --triple 100,800,50 \
   --triple 100,1000,50 \
   --triple 100,1500,50 \
   --triple 100,1000,60 \
   --triple 100,2000,60 \
   --triple 100,1000,80 \
   --triple 100,2000,80 \
   --triple 100,2000,100 \
   --triple 100,3000,100 \
   --triple 100,4000,100 \
   --triple 100,3000,125 \
   --triple 100,4000,125 \
   --triple 100,5000,150 \
   --triple 100,6000,150 \
   --triple 100,5000,200 \
   --triple 100,6000,200 \
   --triple 100,5000,225 \
   --triple 100,6000,225 \
   2> >(tee -a "$ERR_FILE" >&2) | tee -a "$LOG_FILE"

echo -e "\n\n\n searching using compressed index: \n" | tee -a "$LOG_FILE"

/home/xuyifei/projects/bi_index/cmake-build-release/src/final_build search \
    --data /data1/xuyifei/ann_data/spacev1b/spacev1b_base.i8bin \
    --index /data1/xuyifei/ann_data/bi_index_data/final_spacev1b/index1_cmp.bin \
    --query /data1/xuyifei/ann_data/spacev1b/query.i8bin \
    --gt /data1/xuyifei/ann_data/spacev1b/spacev1b_groundtruth_distance.bin \
    --vec-type int8 \
    --dist-type l2 \
    --triple 1,5,2 \
   --triple 1,5,3 \
    --triple 1,10,3 \
   --triple 1,10,5 \
   --triple 1,10,5 \
   --triple 1,20,10 \
   --triple 1,30,10 \
   --triple 1,50,10 \
   --triple 1,100,2 \
   --triple 1,100,5 \
   --triple 1,100,10 \
   --triple 1,100,20 \
   --triple 1,200,20 \
   --triple 1,400,20 \
   --triple 1,600,20 \
   --triple 1,800,20 \
   --triple 1,1000,20 \
   --triple 1,600,25 \
   --triple 1,800,25 \
   --triple 1,1000,25 \
   --triple 1,600,30 \
   --triple 1,800,30 \
   --triple 1,1000,30 \
   --triple 1,600,35 \
   --triple 1,800,35 \
   --triple 1,1000,35 \
   --triple 1,800,45 \
   --triple 1,1000,45 \
   --triple 1,800,60 \
   --triple 1,1000,60 \
   --triple 1,1000,80 \
   --triple 1,2000,80 \
   --triple 1,3000,80 \
   --triple 1,3000,100 \
   --triple 1,4000,100 \
   --triple 1,5000,100 \
   --triple 1,5000,125 \
   --triple 10,10,2 \
   --triple 10,10,3 \
   --triple 10,10,5 \
   --triple 10,20,10 \
   --triple 10,30,10 \
   --triple 10,50,10 \
   --triple 10,100,10 \
   --triple 10,100,20 \
   --triple 10,200,20 \
   --triple 10,600,20 \
   --triple 10,400,25 \
   --triple 10,800,25 \
   --triple 10,400,30 \
   --triple 10,600,30 \
   --triple 10,800,30 \
   --triple 10,1000,30 \
   --triple 10,600,35 \
   --triple 10,1000,35 \
   --triple 10,1000,50 \
   --triple 10,1500,50 \
   --triple 10,800,60 \
   --triple 10,1000,60 \
   --triple 10,1000,80 \
   --triple 10,2000,80 \
   --triple 10,3000,100 \
   --triple 10,4000,100 \
   --triple 10,5000,100 \
   --triple 10,5000,125 \
   --triple 10,6000,125 \
   --triple 100,100,10 \
   --triple 100,200,10 \
   --triple 100,200,15 \
   --triple 100,400,15 \
   --triple 100,600,15 \
   --triple 100,200,20 \
   --triple 100,400,20 \
   --triple 100,600,20 \
   --triple 100,400,25 \
   --triple 100,800,25 \
   --triple 100,400,30 \
   --triple 100,600,30 \
   --triple 100,800,30 \
   --triple 100,1000,30 \
   --triple 100,600,40 \
   --triple 100,800,40 \
   --triple 100,1000,40 \
   --triple 100,800,50 \
   --triple 100,1000,50 \
   --triple 100,1500,50 \
   --triple 100,1000,60 \
   --triple 100,2000,60 \
   --triple 100,1000,80 \
   --triple 100,2000,80 \
   --triple 100,2000,100 \
   --triple 100,3000,100 \
   --triple 100,4000,100 \
   --triple 100,3000,125 \
   --triple 100,4000,125 \
   --triple 100,5000,150 \
   --triple 100,6000,150 \
   --triple 100,5000,200 \
   --triple 100,6000,200 \
   --triple 100,5000,225 \
   --triple 100,6000,225 \
    2> >(tee -a "$ERR_FILE" >&2) | tee -a "$LOG_FILE"




#--triple 1,5,2 \
#    --triple 1,5,3 \
#     --triple 1,10,3 \
#    --triple 1,10,5 \
#    --triple 1,10,5 \
#    --triple 1,20,10 \
#    --triple 1,30,10 \
#    --triple 1,50,10 \
#    --triple 1,100,20 \
#    --triple 1,200,20 \
#    --triple 1,300,20 \
#    --triple 1,400,20 \
#    --triple 1,500,20 \
#    --triple 1,600,20 \
#    --triple 1,800,20 \
#    --triple 1,1000,20 \
#    --triple 1,600,25 \
#    --triple 1,800,25 \
#    --triple 1,1000,25 \
#    --triple 1,600,30 \
#    --triple 1,800,30 \
#    --triple 1,1000,30 \
#    --triple 1,600,35 \
#    --triple 1,800,35 \
#    --triple 1,1000,35 \
#    --triple 1,800,45 \
#    --triple 1,1000,45 \
#    --triple 1,800,60 \
#    --triple 1,1000,60 \
#    --triple 10,10,2 \
#    --triple 10,10,3 \
#    --triple 10,10,5 \
#    --triple 10,20,10 \
#    --triple 10,30,10 \
#    --triple 10,50,10 \
#    --triple 10,100,10 \
#    --triple 10,100,20 \
#    --triple 10,200,20 \
#    --triple 10,400,20 \
#    --triple 10,600,20 \
#    --triple 10,400,25 \
#    --triple 10,600,25 \
#    --triple 10,800,25 \
#    --triple 10,400,30 \
#    --triple 10,600,30 \
#    --triple 10,800,30 \
#    --triple 10,1000,30 \
#    --triple 10,600,35 \
#    --triple 10,800,35 \
#    --triple 10,1000,35 \
#    --triple 10,1000,50 \
#    --triple 10,1500,50 \
#    --triple 100,100,10 \
#    --triple 100,200,10 \
#    --triple 100,200,15 \
#    --triple 100,400,15 \
#    --triple 100,600,15 \
#    --triple 100,100,20 \
#    --triple 100,200,20 \
#    --triple 100,400,20 \
#    --triple 100,600,20 \
#    --triple 100,400,25 \
#    --triple 100,600,25 \
#    --triple 100,800,25 \
#    --triple 100,400,30 \
#    --triple 100,600,30 \
#    --triple 100,800,30 \
#    --triple 100,1000,30 \
#    --triple 100,600,40 \
#    --triple 100,800,40 \
#    --triple 100,1000,40 \
#    --triple 100,800,50 \
#    --triple 100,1000,50 \
#    --triple 100,1500,50 \
#   --triple 1,2000,125 \
#   --triple 1,2000,150 \
#   --triple 1,3000,100 \
#   --triple 1,3000,125 \
#   --triple 1,3000,150 \
#   --triple 1,4000,100 \
#   --triple 1,4000,125 \
#   --triple 1,4000,150 \
#   --triple 1,5000,100 \
#   --triple 1,5000,125 \
#   --triple 1,5000,150 \
#   --triple 1,5000,200 \
#   --triple 10,2000,125 \
#   --triple 10,2000,150 \
#   --triple 10,3000,100 \
#   --triple 10,3000,125 \
#   --triple 10,3000,150 \
#   --triple 10,4000,100 \
#   --triple 10,4000,125 \
#   --triple 10,4000,150 \
#   --triple 10,5000,100 \
#   --triple 10,5000,125 \
#   --triple 10,5000,150 \
#   --triple 10,5000,200 \
#   --triple 100,2000,125 \
#   --triple 100,2000,150 \
#   --triple 100,3000,100 \
#   --triple 100,3000,125 \
#   --triple 100,3000,150 \
#   --triple 100,4000,100 \
#   --triple 100,4000,125 \
#   --triple 100,4000,150 \
#   --triple 100,5000,100 \
#   --triple 100,5000,125 \
#   --triple 100,5000,150 \
#   --triple 100,5000,200 \