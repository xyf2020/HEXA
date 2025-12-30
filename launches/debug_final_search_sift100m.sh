cmake --build ../cmake-build-debug --target final_build

gdb --args /home/xuyifei/projects/bi_index/cmake-build-debug/src/final_build search \
    --data /data1/xuyifei/ann_data/sift100m/base.fbin \
    --index /data1/xuyifei/ann_data/bi_index_data/final_sift100m/index1.bin \
    --query /data1/xuyifei/ann_data/sift100m/query.fbin \
    --gt /data1/xuyifei/ann_data/sift100m/groundtruth.ibin \
    --vec-type float \
    --dist-type l2 \
    --triple 10,10,3