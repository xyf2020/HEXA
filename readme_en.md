# HEXA

## Compile

Step:
1. Modify CmakeLists.txt and set the correct path to nvcc
```
set(CMAKE_CUDA_COMPILER /path/to/nvcc)
```
2. Fill in the /path/to/xxx in the parameters below, then run
```
mkdir cmake-build-release
cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_MAKE_PROGRAM=/path/to/ninja -G Ninja -DPython_EXECUTABLE=/path/to/python -DPython3_EXECUTABLE=/path/to/python -S . -B ./cmake-build-release
cmake --build cmake-build-release --target hello_world

```

## data preparation

Base vector and query vector data format: the binary file stores n vectors of dimension dim, with the structure:
1. The first 8 bytes are two little-endian int32 values, in order: total vector count n and vector dimension dim;
2. Followed by $n\times dim\times sizeof(Type)$ bytes, stored in little-endian row-major order, containing all n vectors of dimension dim;
3. Vector data type Type supports three options: float32 (4 bytes/element), uint8 (1 byte/element), int8 (1 byte/element). Row-major means storing all dimensions of vector 1, then the next vector, and so on.

Ground truth data format: the binary file stores ids and distances
1. The first 8 bytes are two little-endian int32 values, in order: number of queries nq and groundtruth count K per query
2. Followed by $4\times nq\times K$ bytes, stored in little-endian row-major order, uint32, containing neighbor ids for all nq queries
3. Followed by $sizeof(DistType) \times nq\times K$ bytes, stored in little-endian row-major order, containing neighbor distances for all queries

Data source:
| Dataset | Base | Query | Groundtruth | Vector Type | Distance Type |
| -- | -- | -- | -- | --| -- |
| BigANN1B | [BigANN1B Base](https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/bigann/base.1B.u8bin) | [BigANN1B Query 10K](https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/bigann/query.public.10K.u8bin) | [BigANN1B GT](https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/bigann/GT.public.1B.ibin) | uint8 | int32 |
| DEEP1B | [DEEP1B Base](https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/base.1B.fbin) | [DEEPP1B Query 10K](https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/query.public.10K.fbin) | [DEEP1B GT](https://storage.yandexcloud.net/yandex-research/ann-datasets/deep_new_groundtruth.public.10K.bin) | float | float |
| SPACEV1B | [SPACEV1B Base](https://comp21storage.z5.web.core.windows.net/comp21/spacev1b/spacev1b_base.i8bin) | [SPACEV1B Query](https://comp21storage.z5.web.core.windows.net/comp21/spacev1b/query.i8bin) | [SPACEV1B GT](https://comp21storage.z5.web.core.windows.net/comp21/spacev1b/public_query_gt100.bin) | int8 | int |
| SSNPP1B | [SSNPP1B base](https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/FB_ssnpp_database.u8bin) | [SSNPP1B Query 100K](https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/FB_ssnpp_public_queries.u8bin) | - | uint8 | int32 |


Notes:
1. The ground truth file must include distances, mainly because some datasets contain ties where multiple items share the same distance, and distances enable more accurate recall. For the data sources above, BigANN, DEEP, and SPACEV already include distances. For other sources without distances, we provide the python script `gt_to_gt_with_dist.py` to generate the required format with distances from a ground truth file that only contains ids.
2. We strongly recommend a dataset scale of at least 100-million.
3. The SSNPP groundtruth needs to be computed manually. We provide multi-GPU accelerated code to compute groundtruth as follows:
```
mkdir cmake-build-release
cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_MAKE_PROGRAM=/path/to/ninja -G Ninja -DPython_EXECUTABLE=/path/to/python -DPython3_EXECUTABLE=/path/to/python -S . -B ./cmake-build-release
cmake --build cmake-build-release --target make_gt
./cmake-build-release/src/make_gt --base /path/to/ssnpp/base --query /path/to/ssnpp/query --output /tmp_file.bin --dtype uint8 --dist l2 --gpus <gpu list, e.g. 0,1,2,3> --batch_size 1000000 
# modify path in gt_to_gt_with_dist.py 
python gt_to_gt_with_dist.py 
```

## build index

```
final_build build \
  --data <data.bin> \
  --index <index.bin> \
  --vec-type <float|uint8|int8> \
  --dist-type <l2|cosine> \
  --n-graph <int> \
  --ele-per-postlist <int> \
  --out-degree <int> \
  [--dev-list 0,1,2,3] \
  [--limit-n 0]
```

Parameter description:
- data: base vector file
- index: output index file
- vec-type: vector type (float,uint8,int8)
- dist-type: distance type
- n-graph: number of subgraphs (expected, actual may be smaller)
- ele-per-postlist: number of elements in each second-level cluster
- out-degree: graph out-degree
- dev-list: GPU device list to use
- limit-n: limit the number of vectors used for building, 0 means all, greater than 0 means only the first N vectors

Example

```
/home/xuyifei/projects/bi_index/cmake-build-release/src/final_build build \
    --data /data1/xuyifei/ann_data/sift100m/base.fbin \
    --index /data1/xuyifei/ann_data/bi_index_data/final_sift100m/index1.bin \
    --vec-type float \
    --dist-type l2 \
    --n-graph 80 \
    --ele-per-postlist 50000 \
    --out-degree 64 \
    --dev-list 0,1,2,3
```

## Compression(Optional) 
```
final_build compress \
  --index <index.bin> \
  --out <index_cmp.bin> \
  [--dev-list 0,1,2,3]
```

Example:
```
cmake-build-release/src/final_build compress \
  --index /data1/xuyifei/ann_data/bi_index_data/final_sift100m/index1.bin \
  --out /data1/xuyifei/ann_data/bi_index_data/final_sift100m/index1_cmp.bin \
  --dev-list 0,1,2,3
```

## Search and evaluation

```
final_build search \
  --data <data.bin> \
  --index <index.bin> \
  --query <query.bin> \
  --gt <groundtruth.bin> \
  --vec-type <float|uint8|int8> \
  --dist-type <l2|cosine> \
  --triple <K,efSearch,glook[,reach_limit]> \
  --triple <K,efSearch,glook[,reach_limit]> ...
```

Notes:
- triple can be passed multiple times
- `reach_limit` can be omitted, default is 0
- Output includes QPS and recall evaluation
- The same command is used for search whether the index is built directly or produced by compression
- efSearch corresponds to B in the paper, lookGraph corresponds to $K^g$ in the paper, reachLimit corresponds to R in the paper
- efSearch must not be smaller than K

Example:
```
ERR_FILE="/home/xuyifei/projects/bi_index/log/final/sift100m_search_${TIMESTAMP}.err.log"

echo -e "searching using original index: \n" | tee -a "$LOG_FILE"

/home/xuyifei/projects/bi_index/cmake-build-release/src/final_build search \
    --data /data1/xuyifei/ann_data/sift100m/base.fbin \
    --index /data1/xuyifei/ann_data/bi_index_data/final_sift100m/index1.bin \
    --query /data1/xuyifei/ann_data/sift100m/query.fbin \
    --gt /data1/xuyifei/ann_data/sift100m/groundtruth.ibin \
    --vec-type float \
    --dist-type l2 \
    --triple 10,200,16,4 \
    --triple 10,20,2,3\
    --triple 10,20,3,3\
    --triple 10,30,4,4\
    --triple 10,40,5,4\
    --triple 10,70,8,5\
    --triple 10,100,10,6\
    --triple 10,200,16,7\
    --triple 10,400,16,8\
    2> >(tee -a "$ERR_FILE" >&2) | tee -a "$LOG_FILE"
```

## Configuration recommendation (optional)
```
final_build optimize \
  --data <data.bin> \
  --index <index.bin> \
  --query <query.bin> \
  --gt <groundtruth.bin> \
  --vec-type <float|uint8|int8> \
  --dist-type <l2|cosine> \
  --param --K <K> --efSearch <list> --lookGraph <list> --reachLimit <list> 
```

Notes:
- `--param` separates different parameter groups. efSearch corresponds to B in the paper, lookGraph corresponds to $K^g$ in the paper, reachLimit corresponds to R in the paper
- List parameters define the search space and are comma-separated, for example `--efSearch 10,20,30`
- The same command can be used regardless of whether the index is compressed
- The recommended parameters are based on the synthetic queries you provide, which may differ from real queries; we suggest increasing all recommended parameters by one level before use

Example
```
/home/xuyifei/projects/bi_index/cmake-build-release/src/final_build optimize \
    --data /data1/xuyifei/ann_data/sift100m/base.fbin \
    --index /data1/xuyifei/ann_data/bi_index_data/final_sift100m/index1.bin \
    --query /data1/xuyifei/ann_data/sift100m/sampled_query.10k.fbin \
    --gt /data1/xuyifei/ann_data/sift100m/sampled_groundtruth.10k.bin \
    --vec-type float \
    --dist-type l2 \
    --param --K 10 --efSearch 1,3,5,10,20,30,40,50,60,80,100,150,200,300,400,500,600,700,800,900,1000 --lookGraph 1,2,3,4,5,6,7,8,10,12,14,16,18,20,23,26,30,35 --reachLimit 1,2,3,4,5,6,7,8,9,10,12,14,16
```
