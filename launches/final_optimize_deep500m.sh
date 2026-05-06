# /home/xuyifei/projects/bi_index/cmake-build-debug/src/final_build optimize \
#    --data /data1/xuyifei/ann_data/deep500m/deep500m_base.bin \
#    --index /data1/xuyifei/ann_data/bi_index_data/final_deep500m/index1.bin \
#    --query /data1/xuyifei/ann_data/deep500m/query.public.10K.fbin \
#    --gt /data1/xuyifei/ann_data/deep500m/groundtruth_distance.bin \
#     --vec-type float \
#     --dist-type l2 \
#     --param --K 1 \
#     --efSearch 1,2,5,7,10,20,30,40,50,60,80,100,150,200,300,400,500,600,800,1000,1250,1500,1750,2000 \
#     --lookGraph 1,2,4,6,8,10,12,14,16,18,20,25,30,40,50,60,70,80 \
#     --reachLimit 1,2,3,4,5,6,7,8,9,10,12,14,16,18

/home/xuyifei/projects/bi_index/cmake-build-debug/src/final_build optimize \
   --data /data1/xuyifei/ann_data/deep500m/deep500m_base.bin \
   --index /data1/xuyifei/ann_data/bi_index_data/final_deep500m/index1.bin \
   --query /data1/xuyifei/ann_data/deep500m/query.public.10K.fbin \
   --gt /data1/xuyifei/ann_data/deep500m/groundtruth_distance.bin \
    --vec-type float \
    --dist-type l2 \
    --param --K 10 \
    --efSearch 10,20,30,40,50,60,80,100,150,200,300,400,500,600,800,1000,1250,1500,1750,2000 \
    --lookGraph 1,2,4,6,8,10,12,14,16,18,20,25,30,40,50,60,70,80 \
    --reachLimit 1,2,3,4,5,6,7,8,9,10,12,14,16,18,20