TIMESTAMP=$(date +%Y%m%d%H%M%S)
LOG_FILE="/home/xuyifei/projects/bi_index/log/final/deep500m_search_${TIMESTAMP}.log"
ERR_FILE="/home/xuyifei/projects/bi_index/log/final/deep500m_search_${TIMESTAMP}.err.log"

echo -e "searching using original index: \n" | tee -a "$LOG_FILE"

/home/xuyifei/projects/bi_index/cmake-build-release/src/final_build search \
   --data /data1/xuyifei/ann_data/deep500m/deep500m_base.bin \
   --index /data1/xuyifei/ann_data/bi_index_data/final_deep500m/index1.bin \
   --query /data1/xuyifei/ann_data/deep500m/query.public.10K.fbin \
   --gt /data1/xuyifei/ann_data/deep500m/groundtruth_distance.bin \
   --vec-type float \
   --dist-type l2 \
    --triple 1,5,2,5 \
   --triple 1,5,3,5 \
    --triple 1,10,3,5 \
   --triple 1,10,5,5 \
   --triple 1,10,5,5 \
   --triple 1,50,5,5 \
   --triple 1,20,10,6 \
   --triple 1,30,10,6 \
   --triple 1,50,10,6 \
   --triple 1,100,10,6 \
   --triple 1,100,20,6 \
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
   --triple 1,600,35,10 \
   --triple 1,800,35,10 \
   --triple 1,1000,35,10 \
   --triple 1,800,45,10 \
   --triple 1,1000,45,10 \
   --triple 1,800,60,10 \
   --triple 1,1000,60,10 \
   --triple 1,1000,80,12 \
   --triple 1,2000,80,12 \
   --triple 10,20,10,5 \
   --triple 10,30,10,6 \
   --triple 10,50,10,6 \
   --triple 10,100,10,6 \
   --triple 10,100,20,6 \
   --triple 10,200,20,6 \
   --triple 10,600,20,6 \
   --triple 10,400,25 \
   --triple 10,800,25 \
   --triple 10,400,30 \
   --triple 10,600,30 \
   --triple 10,800,30 \
   --triple 10,1000,30 \
   --triple 10,600,35 \
   --triple 10,800,35 \
   --triple 10,1000,35 \
   --triple 10,1000,50 \
   --triple 10,1500,50 \
   --triple 10,800,60 \
   --triple 10,1000,60,10 \
   --triple 10,1000,80,10 \
   --triple 10,2000,80,10 \
   2> >(tee -a "$ERR_FILE" >&2) | tee -a "$LOG_FILE"
   # --triple 100,200,10,5 \
   # --triple 100,200,15,5 \
   # --triple 100,400,15,6 \
   # --triple 100,600,15,6 \
   # --triple 100,200,20,6 \
   # --triple 100,400,20,6 \
   # --triple 100,600,20,6 \
   # --triple 100,400,25,6 \
   # --triple 100,600,25,6 \
   # --triple 100,800,25 \
   # --triple 100,400,30 \
   # --triple 100,600,30 \
   # --triple 100,800,30 \
   # --triple 100,1000,30 \
   # --triple 100,600,40 \
   # --triple 100,800,40 \
   # --triple 100,1000,40 \
   # --triple 100,800,50 \
   # --triple 100,1000,50 \
   # --triple 100,1500,50 \
   # --triple 100,1000,60 \
   # --triple 100,2000,60,10 \
   # --triple 100,1000,80,10 \
   # --triple 100,2000,80,10 \

# echo -e "\n\n\n searching using compressed index: \n" | tee -a "$LOG_FILE"

# /home/xuyifei/projects/bi_index/cmake-build-release/src/final_build search \
#    --data /data1/xuyifei/ann_data/deep500m/deep500m_base.bin \
#    --index /data1/xuyifei/ann_data/bi_index_data/final_deep500m/index1_cmp.bin \
#    --query /data1/xuyifei/ann_data/deep500m/query.public.10K.fbin \
#    --gt /data1/xuyifei/ann_data/deep500m/groundtruth_distance.bin \
#    --vec-type float \
#    --dist-type l2 \
#     --triple 1,5,2,5 \
#    --triple 1,5,3,5 \
#     --triple 1,10,3,5 \
#    --triple 1,10,5,5 \
#    --triple 1,10,5,5 \
#    --triple 1,50,5,5 \
#    --triple 1,20,10,6 \
#    --triple 1,30,10,6 \
#    --triple 1,50,10,6 \
#    --triple 1,100,10,6 \
#    --triple 1,100,20,6 \
#    --triple 1,200,20 \
#    --triple 1,400,20 \
#    --triple 1,600,20 \
#    --triple 1,800,20 \
#    --triple 1,1000,20 \
#    --triple 1,600,25 \
#    --triple 1,800,25 \
#    --triple 1,1000,25 \
#    --triple 1,600,30 \
#    --triple 1,800,30 \
#    --triple 1,1000,30 \
#    --triple 1,600,35,10 \
#    --triple 1,800,35,10 \
#    --triple 1,1000,35,10 \
#    --triple 1,800,45,10 \
#    --triple 1,1000,45,10 \
#    --triple 1,800,60,10 \
#    --triple 1,1000,60,10 \
#    --triple 1,1000,80,12 \
#    --triple 1,2000,80,12 \
#    --triple 10,20,10,5 \
#    --triple 10,30,10,6 \
#    --triple 10,50,10,6 \
#    --triple 10,100,10,6 \
#    --triple 10,100,20,6 \
#    --triple 10,200,20,6 \
#    --triple 10,600,20,6 \
#    --triple 10,400,25 \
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
#    --triple 10,800,60 \
#    --triple 10,1000,60,10 \
#    --triple 10,1000,80,10 \
#    --triple 10,2000,80,10 \
#    --triple 100,200,10,5 \
#    --triple 100,200,15,5 \
#    --triple 100,400,15,6 \
#    --triple 100,600,15,6 \
#    --triple 100,200,20,6 \
#    --triple 100,400,20,6 \
#    --triple 100,600,20,6 \
#    --triple 100,400,25,6 \
#    --triple 100,600,25,6 \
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
#    --triple 100,1000,60 \
#    --triple 100,2000,60,10 \
#    --triple 100,1000,80,10 \
#    --triple 100,2000,80,10 \
#    2> >(tee -a "$ERR_FILE" >&2) | tee -a "$LOG_FILE"

