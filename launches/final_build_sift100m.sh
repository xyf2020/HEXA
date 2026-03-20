/home/xuyifei/projects/bi_index/cmake-build-release/src/final_build build \
    --data /data1/xuyifei/ann_data/sift100m/base.fbin \
    --index /data1/xuyifei/ann_data/bi_index_data/final_sift100m/index1_sparse.bin \
    --vec-type float \
    --dist-type l2 \
    --n-graph 80 \
    --ele-per-postlist 50000 \
    --out-degree 48 \
    --dev-list 0,1,2,3