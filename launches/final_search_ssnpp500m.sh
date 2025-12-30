TIMESTAMP=$(date +%Y%m%d%H%M%S)
LOG_FILE="/home/xuyifei/projects/bi_index/log/final/ssnpp500m_search_${TIMESTAMP}.log"
ERR_FILE="/home/xuyifei/projects/bi_index/log/final/ssnpp500m_search_${TIMESTAMP}.err.log"

echo -e "searching using original index: \n" | tee -a "$LOG_FILE"

/home/xuyifei/projects/bi_index/cmake-build-release/src/final_build search \
   --data /data1/xuyifei/ann_data/ssnpp500m/ssnpp500m_base.u8bin \
   --index /data1/xuyifei/ann_data/bi_index_data/final_ssnpp500m/index1.bin \
   --query /home/xuyifei/ann_data/ssnpp500m/ssnpp500m_query20k.bin \
   --gt /home/xuyifei/ann_data/ssnpp500m/groundtruth_distance.bin \
   --vec-type uint8 \
   --dist-type l2 \
      --triple 1,10,5,10 \
   --triple 1,10,5,10 \
   --triple 1,20,10,10 \
   --triple 1,30,10,10 \
   --triple 1,50,10,10 \
   --triple 1,100,2,15 \
   --triple 1,100,5,15 \
   --triple 1,100,10,15 \
   --triple 1,100,20,15 \
   --triple 1,200,20,20 \
   --triple 1,400,20,20 \
   --triple 1,600,20,20 \
   --triple 1,800,20,20 \
   --triple 1,1000,20,20 \
   --triple 1,600,25,25 \
   --triple 1,800,25,25 \
   --triple 1,1000,25,25 \
   --triple 1,600,30,25 \
   --triple 1,800,30,25 \
   --triple 1,1000,30,25 \
   --triple 1,600,35,25 \
   --triple 1,800,35,25 \
   --triple 1,1000,35,25 \
   --triple 1,800,45,25 \
   --triple 1,1000,45,25 \
   --triple 1,800,60,25 \
   --triple 1,1000,60,25 \
   --triple 1,1000,80,25 \
   --triple 1,2000,80,25 \
   --triple 1,2000,80,40 \
   --triple 1,3000,90,40 \
   --triple 1,4000,100,40 \
   --triple 1,900,40,20\
   --triple 1,1800,70,35\
   --triple 1,3500,100,45 \
   --triple 1,5500,150,55 \
   --triple 1,8000,160,70 \
   --triple 10,100,10,10 \
   --triple 10,100,20,10 \
   --triple 10,200,20,15 \
   --triple 10,600,20,15 \
   --triple 10,400,25,15 \
   --triple 10,800,25,15 \
   --triple 10,400,30,15 \
   --triple 10,600,30,15 \
   --triple 10,800,30,20 \
   --triple 10,1000,30,20 \
   --triple 10,600,35,20 \
   --triple 10,800,35,20 \
   --triple 10,1000,35,20 \
   --triple 10,1000,50,20 \
   --triple 10,1500,50,25 \
   --triple 10,800,60,25 \
   --triple 10,1000,60,25 \
   --triple 10,1000,80,25 \
   --triple 10,2000,80,25 \
   --triple 10,1000,60,25 \
   --triple 10,1000,80,25 \
   --triple 10,2000,80,25 \
   --triple 10,1800,50,25\
   --triple 10,4500,100,40\
   --triple 10,7000,150,60\
   --triple 10,9000,180,70\
   --triple 100,200,10,15 \
   --triple 100,200,15,15 \
   --triple 100,400,15,20 \
   --triple 100,600,15,20 \
   --triple 100,200,20,25 \
   --triple 100,400,20,25 \
   --triple 100,600,20,25 \
   --triple 100,400,25,25 \
   --triple 100,600,25,25 \
   --triple 100,800,25,25 \
   --triple 100,400,30,25 \
   --triple 100,600,30,25 \
   --triple 100,800,30,25 \
   --triple 100,1000,30,25 \
   --triple 100,600,40,25 \
   --triple 100,800,40,25 \
   --triple 100,1000,40,25 \
   --triple 100,800,50,25 \
   --triple 100,1000,50,25 \
   --triple 100,1500,50,25 \
   --triple 100,1000,60,25 \
   --triple 100,2000,60,25 \
   --triple 100,1000,80,25 \
   --triple 100,2000,80,25 \
   --triple 100,2000,60,25 \
   --triple 100,1000,80,25 \
   --triple 100,2000,80,25 \
   --triple 100,1800,50,25\
   --triple 100,4500,100,40\
   --triple 100,7000,150,60\
   --triple 100,9000,180,70\
   2> >(tee -a "$ERR_FILE" >&2) | tee -a "$LOG_FILE"

echo -e "\n\n\n searching using compressed index: \n" | tee -a "$LOG_FILE"

/home/xuyifei/projects/bi_index/cmake-build-release/src/final_build search \
   --data /data1/xuyifei/ann_data/ssnpp500m/ssnpp500m_base.u8bin \
   --index /data1/xuyifei/ann_data/bi_index_data/final_ssnpp500m/index1_cmp.bin \
   --query /home/xuyifei/ann_data/ssnpp500m/ssnpp500m_query20k.bin \
   --gt /home/xuyifei/ann_data/ssnpp500m/groundtruth_distance.bin \
    --vec-type uint8 \
    --dist-type l2 \
      --triple 1,10,5,10 \
   --triple 1,10,5,10 \
   --triple 1,20,10,10 \
   --triple 1,30,10,10 \
   --triple 1,50,10,10 \
   --triple 1,100,2,15 \
   --triple 1,100,5,15 \
   --triple 1,100,10,15 \
   --triple 1,100,20,15 \
   --triple 1,200,20,20 \
   --triple 1,400,20,20 \
   --triple 1,600,20,20 \
   --triple 1,800,20,20 \
   --triple 1,1000,20,20 \
   --triple 1,600,25,25 \
   --triple 1,800,25,25 \
   --triple 1,1000,25,25 \
   --triple 1,600,30,25 \
   --triple 1,800,30,25 \
   --triple 1,1000,30,25 \
   --triple 1,600,35,25 \
   --triple 1,800,35,25 \
   --triple 1,1000,35,25 \
   --triple 1,800,45,25 \
   --triple 1,1000,45,25 \
   --triple 1,800,60,25 \
   --triple 1,1000,60,25 \
   --triple 1,1000,80,25 \
   --triple 1,2000,80,25 \
   --triple 1,2000,80,40 \
   --triple 1,3000,90,40 \
   --triple 1,4000,100,40 \
   --triple 1,900,40,20\
   --triple 1,1800,70,35\
   --triple 1,3500,100,45 \
   --triple 1,5500,150,55 \
   --triple 1,8000,160,70 \
   --triple 10,100,10,10 \
   --triple 10,100,20,10 \
   --triple 10,200,20,15 \
   --triple 10,600,20,15 \
   --triple 10,400,25,15 \
   --triple 10,800,25,15 \
   --triple 10,400,30,15 \
   --triple 10,600,30,15 \
   --triple 10,800,30,20 \
   --triple 10,1000,30,20 \
   --triple 10,600,35,20 \
   --triple 10,800,35,20 \
   --triple 10,1000,35,20 \
   --triple 10,1000,50,20 \
   --triple 10,1500,50,25 \
   --triple 10,800,60,25 \
   --triple 10,1000,60,25 \
   --triple 10,1000,80,25 \
   --triple 10,2000,80,25 \
   --triple 10,1000,60,25 \
   --triple 10,1000,80,25 \
   --triple 10,2000,80,25 \
   --triple 10,1800,50,25\
   --triple 10,4500,100,40\
   --triple 10,7000,150,60\
   --triple 10,9000,180,70\
   --triple 100,200,10,15 \
   --triple 100,200,15,15 \
   --triple 100,400,15,20 \
   --triple 100,600,15,20 \
   --triple 100,200,20,25 \
   --triple 100,400,20,25 \
   --triple 100,600,20,25 \
   --triple 100,400,25,25 \
   --triple 100,600,25,25 \
   --triple 100,800,25,25 \
   --triple 100,400,30,25 \
   --triple 100,600,30,25 \
   --triple 100,800,30,25 \
   --triple 100,1000,30,25 \
   --triple 100,600,40,25 \
   --triple 100,800,40,25 \
   --triple 100,1000,40,25 \
   --triple 100,800,50,25 \
   --triple 100,1000,50,25 \
   --triple 100,1500,50,25 \
   --triple 100,1000,60,25 \
   --triple 100,2000,60,25 \
   --triple 100,1000,80,25 \
   --triple 100,2000,80,25 \
   --triple 100,2000,60,25 \
   --triple 100,1000,80,25 \
   --triple 100,2000,80,25 \
   --triple 100,1800,50,25\
   --triple 100,4500,100,40\
   --triple 100,7000,150,60\
   --triple 100,9000,180,70\
    2> >(tee -a "$ERR_FILE" >&2) | tee -a "$LOG_FILE"






   #  
   # --triple 1,10,5,10 \
   # --triple 1,10,5,15 \
   # --triple 1,20,10,15 \
   # --triple 1,30,10,15 \
   # --triple 1,50,10,15 \
   # --triple 1,100,2,20 \
   # --triple 1,100,5,20 \
   # --triple 1,100,10,20 \
   # --triple 1,100,20,20 \
   # --triple 1,200,20,25 \
   # --triple 1,400,20,25 \
   # --triple 1,600,20,25 \
   # --triple 1,800,20,25 \
   # --triple 1,1000,20,25 \
   # --triple 1,600,25,25 \
   # --triple 1,800,25,25 \
   # --triple 1,1000,25,25 \
   # --triple 1,600,30,25 \
   # --triple 1,800,30,25 \
   # --triple 1,1000,30,25 \
   # --triple 1,600,35,25 \
   # --triple 1,800,35,25 \
   # --triple 1,1000,35,25 \
   # --triple 1,800,45,25 \
   # --triple 1,1000,45,25 \
   # --triple 1,800,60,25 \
   # --triple 1,1000,60,25 \
   # --triple 1,1000,80,25 \
   # --triple 1,2000,80,25 \
   # --triple 10,100,10,10 \
   # --triple 10,100,20,10 \
   # --triple 10,200,20,15 \
   # --triple 10,600,20,15 \
   # --triple 10,400,25,15 \
   # --triple 10,800,25,15 \
   # --triple 10,400,30,15 \
   # --triple 10,600,30,15 \
   # --triple 10,800,30,20 \
   # --triple 10,1000,30,20 \
   # --triple 10,600,35,20 \
   # --triple 10,800,35,20 \
   # --triple 10,1000,35,20 \
   # --triple 10,1000,50,20 \
   # --triple 10,1500,50,25 \
   # --triple 10,800,60,25 \
   # --triple 10,1000,60,25 \
   # --triple 10,1000,80,25 \
   # --triple 10,2000,80,25 \
   # --triple 100,200,10,10,15 \
   # --triple 100,200,15,15 \
   # --triple 100,400,15,15 \
   # --triple 100,600,15,15 \
   # --triple 100,200,20,20 \
   # --triple 100,400,20,20 \
   # --triple 100,600,20,20 \
   # --triple 100,400,25,20 \
   # --triple 100,600,25,20 \
   # --triple 100,800,25,20 \
   # --triple 100,400,30,20 \
   # --triple 100,600,30,20 \
   # --triple 100,800,30,20 \
   # --triple 100,1000,30,25 \
   # --triple 100,600,40,25 \
   # --triple 100,800,40,25 \
   # --triple 100,1000,40,25 \
   # --triple 100,800,50,25 \
   # --triple 100,1000,50,25 \
   # --triple 100,1500,50,25 \
   # --triple 100,1000,60,25 \
   # --triple 100,2000,60,25 \
   # --triple 100,1000,80,25 \
   # --triple 100,2000,80,25 \