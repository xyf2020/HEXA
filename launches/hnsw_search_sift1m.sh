python /home/xuyifei/projects/bi_index/benchmark-python/bm_faiss.py search \
    --query_path /data1/xuyifei/ann_data/sift1m/sift1m_query.fbin \
    --gt_path /data1/xuyifei/ann_data/sift1m/sift1m_groundtruth.ibin \
    --index_path /data1/xuyifei/ann_data/faiss/sift1m/index.faiss \
    --dtype float32 \
    --distance l2 \
    --k_ef '1:2,1:3,1:5,1:10,1:20,1:40,1:60,10:10,10:30,10:50,10:70,10:100'