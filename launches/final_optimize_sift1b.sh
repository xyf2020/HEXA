/home/xuyifei/projects/bi_index/cmake-build-debug/src/final_build optimize \
   --data /data1/xuyifei/ann_data/sift1b/base.1B.u8bin \
   --index /data1/xuyifei/ann_data/bi_index_data/final_sift1b/index1.bin \
    --query /data1/xuyifei/ann_data/sift1b/synth_query.10K.u8bin \
    --gt /data1/xuyifei/ann_data/sift1b/synth_groundtruth_distance.bin \
    --vec-type uint8 \
    --dist-type l2 \
    --param --K 10 --efSearch 10,20,30,40,50,60,80,100,150,200,300,400,500,600,800,1000,1250,1500,1750,2000 --lookGraph 1,2,4,6,8,10,12,14,16,18,20,25,30,40,50,60,70,80 --reachLimit 1,2,3,4,5,6,7,8,9,10,12,14,16,18