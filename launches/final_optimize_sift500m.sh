cmake --build /home/xuyifei/projects/bi_index/cmake-build-release --target final_build
/home/xuyifei/projects/bi_index/cmake-build-release/src/final_build optimize \
    --data /data1/xuyifei/ann_data/sift500m/base.500m.u8bin \
    --index /data1/xuyifei/ann_data/bi_index_data/final_sift500m/index1.bin \
    --query /data1/xuyifei/ann_data/sift500m/query.public.10K.u8bin \
    --gt /data1/xuyifei/ann_data/sift500m/gt.10K.bin \
    --vec-type uint8 \
    --dist-type l2 \
    --param --K 10 --efSearch 10,15,20,25,30,40,50,60,80,100,130,160,200,250,300,350,400,450,500,600,700,800 --lookGraph 2,3,4,5,6,7,8,9,10,12,14,16,18,20,23,26,30,35 --reachLimit 2,3,4,5,6,8,10,12,14,16,18,20,22,24,26,28

# /home/xuyifei/projects/bi_index/cmake-build-release/src/final_build optimize \
#     --data /data1/xuyifei/ann_data/sift500m/base.500m.u8bin \
#     --index /data1/xuyifei/ann_data/bi_index_data/final_sift500m/index1.bin \
#     --query /data1/xuyifei/ann_data/sift500m/query.public.10K.u8bin \
#     --gt /data1/xuyifei/ann_data/sift500m/gt.10K.bin \
#     --vec-type uint8 \
#     --dist-type l2 \
#     --param --K 1 --efSearch 2,3,4,6,8,10,15,20,25,30,40,50,60,80,100,130,160,200,250,300,350,400,450,500 --lookGraph 2,3,4,5,6,7,8,9,10,12,14,16,18,20,23,26,30,35 --reachLimit 2,3,4,5,6,8,10,12,14,16,18,20,22,24,26,28
