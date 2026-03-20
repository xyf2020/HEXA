/home/xuyifei/projects/bi_index/cmake-build-release/src/final_build optimize \
    --data /data1/xuyifei/ann_data/sift100m/base.fbin \
    --index /data1/xuyifei/ann_data/bi_index_data/final_sift100m/index1_sparse.bin \
    --query /data1/xuyifei/ann_data/sift100m/sampled_query.10k.fbin \
    --gt /data1/xuyifei/ann_data/sift100m/sampled_groundtruth.10k.bin \
    --vec-type float \
    --dist-type l2 \
    --param --K 10 --efSearch 1,3,5,10,20,30,40,50,60,80,100,150,200,300,400,500,600,700,800,900,1000 --lookGraph 1,2,3,4,5,6,7,8,10,12,14,16,18,20,23,26,30,35 --reachLimit 1,2,3,4,5,6,8,10,12,14,16