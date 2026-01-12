/home/xuyifei/projects/bi_index/cmake-build-release/src/final_build optimize \
    --data /data1/xuyifei/ann_data/deep500m/deep500m_base.bin \
    --index /data1/xuyifei/ann_data/bi_index_data/final_deep100m/index1.bin \
    --query /home/xuyifei/ann_data/deep100m/deep100m_sampled_query.10K.fbin \
    --gt /home/xuyifei/ann_data/deep100m/deep100m_sampled_groundtruth.10K.bin \
    --vec-type float \
    --dist-type l2 \
    --param --K 10 --efSearch 10,20,30,40,50,60,80,100,150,200,300,400,500,600 --lookGraph 1,2,3,4,5,6,7,8,10,12,14,16,18,20,25,30 --reachLimit 1,2,3,4,5,6,7,8,9,10,12,15,18