python /home/xuyifei/projects/bi_index/benchmark-python/bm_faiss.py build \
    --base_path /data1/xuyifei/ann_data/sift500m/base.500m.u8bin \
    --index_path /data1/xuyifei/ann_data/faiss/sift500m/index.faiss \
    --dtype uint8 \
    --distance l2 \
    --M 48 \
    --chunk_size 200000

python /home/xuyifei/projects/bi_index/benchmark-python/bm_faiss.py search \
    --query_path /data1/xuyifei/ann_data/sift500m/query.public.10K.u8bin \
    --gt_path /data1/xuyifei/ann_data/sift500m/gt.10K.bin \
    --index_path /data1/xuyifei/ann_data/faiss/sift500m/index.faiss \
    --dtype uint8 \
    --distance l2 \
    --threads 32 \
    --k_ef '1:10,1:20,1:40,1:60,1:80,1:100,1:150,1:200,1:400,1:600,10:30,10:50,10:70,10:100,10:150,10:200,10:300,10:400,10:600,10:800' 