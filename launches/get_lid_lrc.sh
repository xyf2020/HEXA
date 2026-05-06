cmake --build /home/xuyifei/projects/bi_index/cmake-build-release --target lid_lrc

echo "build done"

# /home/xuyifei/projects/bi_index/cmake-build-release/src/lid_lrc \
#     --base /data1/xuyifei/ann_data/sift1b/base.1B.u8bin \
#     --query /data1/xuyifei/ann_data/sift1b/query.public.10K.u8bin \
#     --output /home/xuyifei/projects/bi_index/test_data/dims/sift1b_u8_lid_lrc.txt \
#     --k 1,10,100 \
#     --dtype uint8 \
#     --gpus 0,1,2,3 \
#     --batch_size 16384 \
#     --scale_factor 0.02 \
#     --nq 4096

# echo "sift1b done"

# /home/xuyifei/projects/bi_index/cmake-build-release/src/lid_lrc \
#     --base /home/xuyifei/ann_data/spacev1b/spacev1b_base.i8bin \
#     --query /data1/xuyifei/ann_data/spacev1b/query.i8bin \
#     --output /home/xuyifei/projects/bi_index/test_data/dims/spacev1b_i8_lid_lrc.txt \
#     --k 1,10,100 \
#     --dtype int8 \
#     --gpus 0,1,2,3 \
#     --batch_size 16384 \
#     --scale_factor 0.1 \
#     --nq 4096

# echo "spacev1b done"

/home/xuyifei/projects/bi_index/cmake-build-release/src/lid_lrc \
    --base /home/xuyifei/ann_data/deep1b/base.1B.fbin \
    --query /home/xuyifei/ann_data/deep1b/query.public.10K.fbin \
    --output /home/xuyifei/projects/bi_index/test_data/dims/deep1b_fbin_lid_lrc.txt \
    --k 1,10,100 \
    --dtype float \
    --gpus 0,1,2,3 \
    --batch_size 16384 \
    --scale_factor 1.0 \
    --nq 4096
    
echo "deep1b done"

# /home/xuyifei/projects/bi_index/cmake-build-release/src/lid_lrc \
#     --base /home/xuyifei/ann_data/ssnpp/FB_ssnpp_database.u8bin \
#     --query /home/xuyifei/ann_data/ssnpp/FB_ssnpp_public_queries.u8bin \
#     --output /home/xuyifei/projects/bi_index/test_data/dims/ssnpp_u8_lid_lrc.txt \
#     --k 1,10,100 \
#     --dtype uint8 \
#     --gpus 0,1,2,3 \
#     --batch_size 16384 \
#     --scale_factor 0.1 \
#     --nq 4096

# echo "ssnpp done"
