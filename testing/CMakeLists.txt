add_executable(test_hardware test_hardware.cu)
add_test(NAME test_hardware COMMAND test_hardware)

add_executable(test_file_vector_reader test_file_vector_reader.cpp ${SOURCE_FILES})
add_test(NAME test_file_vector_reader COMMAND test_file_vector_reader --base /home/xuyifei/ann_data/bigann1b/base.1B.u8bin --vector_type uint8 -m 10000)

add_executable(test_kmeans test_kmeans.cu ${SOURCE_FILES})
add_test(NAME test_kmeans COMMAND test_kmeans --base /data1/xuyifei/ann_data/sift1m/base.fbin --vector_type float -k 100 -q /data1/xuyifei/ann_data/sift1m/sift1m_query.fbin -g /data1/xuyifei/ann_data/sift1m/sift1m_groundtruth.ibin)

add_executable(test_compute_utils test_compute_utils.cu ${SOURCE_FILES})
add_test(NAME test_compute_utils COMMAND test_compute_utils)


add_executable(test_pq test_pq.cu ${SOURCE_FILES})
set_target_properties(test_pq PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} --ptxas-options=-v --resource-usage")
add_test(NAME test_pq_sift10m COMMAND test_pq -b /home/xuyifei/ann_data/sift10m/sift10m_base.fbin
        -q /home/xuyifei/ann_data/sift10m/sift10m_query.fbin
        --base_vector_type float --distType l2 --byte_per_vec 32
        --index_prefix /home/xuyifei/projects/bi_index/test_data/sift10m
        -g /home/xuyifei/ann_data/sift10m/sift10m_groundtruth.ibin
        -k 100)

add_test(NAME test_pq_sift1m COMMAND test_pq -b /home/xuyifei/ann_data/sift1m/base.fbin
        -q /home/xuyifei/ann_data/sift1m/sift1m_query.fbin
        --base_vector_type float --distType l2 --byte_per_vec 32
        --index_prefix /home/xuyifei/projects/bi_index/test_data/sift1m
        -g /home/xuyifei/ann_data/sift1m/sift1m_groundtruth.ibin
        -k 100)

add_test(NAME test_pq_sift100m COMMAND test_pq -b /home/xuyifei/ann_data/sift100m/base.fbin
        -q /home/xuyifei/ann_data/sift100m/query.fbin
        --base_vector_type float
        --distType l2
        --byte_per_vec 32
        --index_prefix /home/xuyifei/projects/bi_index/test_data/sift100m
        -g /home/xuyifei/ann_data/sift100m/groundtruth.ibin
        -k 100)

add_executable(test_permute test_permute.cu)
add_test(NAME test_permute COMMAND test_permute)

add_executable(test_build_rpq test_build_rpq.cu ${SOURCE_FILES})
add_test(NAME test_build_rpq_sift1m COMMAND test_build_rpq -b /home/xuyifei/ann_data/sift1m/base.fbin
        --base_vector_type float --byte_per_vec 32 -c 4
        --index_prefix /home/xuyifei/projects/bi_index/test_data/rpq_sift1m)

add_test(NAME test_build_rpq_sift10m COMMAND test_build_rpq -b /home/xuyifei/ann_data/sift10m/sift10m_base.fbin
        --base_vector_type float --byte_per_vec 32 -c 20
        --index_prefix /home/xuyifei/projects/bi_index/test_data/rpq_sift10m)

add_test(NAME test_build_rpq_sift100m COMMAND test_build_rpq -b /home/xuyifei/ann_data/sift100m/base.fbin
        --base_vector_type float --byte_per_vec 32 -c 100
        --index_prefix /home/xuyifei/projects/bi_index/test_data/rpq_sift100m)


add_executable(test_scan_rapq test_scan_rapq.cu ${SOURCE_FILES})
add_test(NAME test_scan_rapq_sift1m COMMAND test_scan_rapq -b /home/xuyifei/ann_data/sift1m/base.fbin
        -q /home/xuyifei/ann_data/sift1m/sift1m_query.fbin
        --base_vector_type float
        -g /home/xuyifei/ann_data/sift1m/sift1m_groundtruth.ibin
        --index_prefix /home/xuyifei/projects/bi_index/test_data/rpq_sift1m
        -k 100
        -l 2)

add_test(NAME test_scan_rapq_sift10m COMMAND test_scan_rapq -b /home/xuyifei/ann_data/sift10m/sift10m_base.fbin
        -q /home/xuyifei/ann_data/sift10m/sift10m_query.fbin
        --base_vector_type float
        -g /home/xuyifei/ann_data/sift10m/sift10m_groundtruth.ibin
        --index_prefix /home/xuyifei/projects/bi_index/test_data/rpq_sift10m
        -k 100
        -l 8)

add_executable(test_graph_builder test_graph_builder.cu ${SOURCE_FILES})
#target_link_libraries(test_graph_builder numa)
add_test(NAME test_graph_builder_sift1m COMMAND test_graph_builder
        -b /home/xuyifei/ann_data/sift1m/base.fbin
        --base_vector_type float
        --index_prefix /home/xuyifei/projects/bi_index/test_data/rpq_sift1m
        --degree 32
        --distType l2
        --efConstruction 100)

add_test(NAME test_graph_builder_sift10m COMMAND test_graph_builder
        -b /home/xuyifei/ann_data/sift10m/sift10m_base.fbin
        --base_vector_type float
        --index_prefix /home/xuyifei/projects/bi_index/test_data/rpq_sift10m
        --degree 32
        --distType l2
        --efConstruction 100)

add_executable(test_in_mem_ivf_graph_searcher test_in_mem_ivf_graph_searcher.cpp ${SOURCE_FILES})
add_test(NAME test_sift1m_in_mem_ivf_graph_searcher COMMAND test_in_mem_ivf_graph_searcher
        --base /home/xuyifei/ann_data/sift1m/base.fbin
        --base_vector_type float
        --index_prefix /home/xuyifei/projects/bi_index/test_data/rpq_sift1m
        --disType l2 --query /home/xuyifei/ann_data/sift1m/sift1m_query.fbin
        --groundtruth /home/xuyifei/ann_data/sift1m/sift1m_groundtruth.ibin
        --lookCls 2
        --topk 100
        --lookVec 200
        --efSearch 200
)

add_test(NAME test_sift10m_in_mem_ivf_graph_searcher COMMAND test_in_mem_ivf_graph_searcher
        --base /home/xuyifei/ann_data/sift10m/sift10m_base.fbin
        --base_vector_type float
        --index_prefix /home/xuyifei/projects/bi_index/test_data/rpq_sift10m
        --disType l2
        --query /home/xuyifei/ann_data/sift10m/sift10m_query.fbin
        --groundtruth /home/xuyifei/ann_data/sift10m/sift10m_groundtruth.ibin
        --lookCls 2
        --topk 100
        --lookVec 200
        --efSearch 200
)

add_executable(test_numa test_numa.cpp ${SOURCE_FILES})
#target_link_libraries(test_numa numa)
add_test(NAME test_numa COMMAND test_numa)

add_executable(test_build_subgroup test_build_subgroup.cu ${SOURCE_FILES})
add_test(NAME test_build_subgroup_sift1m COMMAND test_build_subgroup
        -b /home/xuyifei/ann_data/sift1m/base.fbin
        --base_vector_type float
        --index_prefix /home/xuyifei/projects/bi_index/test_data/rpq_sift1m
        -e 1000
        -t 4
        -i 20
        --efConstruction 200
        --distType l2
        --degree 32
)

add_test(NAME test_build_subgroup_sift10m COMMAND test_build_subgroup
        -b /home/xuyifei/ann_data/sift10m/sift10m_base.fbin
        --base_vector_type float
        --index_prefix /home/xuyifei/projects/bi_index/test_data/rpq_sift10m
        -e 1000
        -t 4
        -i 20
        --efConstruction 200
        --distType l2
        --degree 32
)

add_executable(test_postlist_search test_postlist_searcher.cpp ${SOURCE_FILES})
add_test(NAME test_postlist_searcher_sift1m COMMAND test_postlist_search
        -b /home/xuyifei/ann_data/sift1m/base.fbin
        --base_vector_type float
        --index_prefix /data1/xuyifei/ann_data/bi_index_data/sift1m
        --distType l2
        --query /home/xuyifei/ann_data/sift1m/sift1m_query.fbin
        --groundtruth /home/xuyifei/ann_data/sift1m/sift1m_groundtruth.ibin
        --topk 100
        --lookVec 200
        --lookPst 10
        --efSearch 50
)
add_test(NAME test_postlist_searcher_sift10m COMMAND test_postlist_search
        -b /home/xuyifei/ann_data/sift10m/sift10m_base.fbin
        --base_vector_type float
        --index_prefix /data1/xuyifei/ann_data/bi_index_data/rpq_sift10m
        --distType l2
        --query /home/xuyifei/ann_data/sift10m/sift10m_query.fbin
        --groundtruth /home/xuyifei/ann_data/sift10m/sift10m_groundtruth.ibin
        --topk 100
        --lookVec 200
        --lookPst 20
        --efSearch 40
)

add_executable(test_out_mem_search test_out_mem_search.cpp ${SOURCE_FILES})
add_test(NAME test_out_mem_search_sift1m COMMAND test_out_mem_search
        -b /home/xuyifei/ann_data/sift1m/base.fbin
        --base_vector_type float
        --index_prefix /home/xuyifei/projects/bi_index/test_data/rpq_sift1m
        --disType l2
        --query /home/xuyifei/ann_data/sift1m/sift1m_query.fbin
        --groundtruth /home/xuyifei/ann_data/sift1m/sift1m_groundtruth.ibin
        --topk 100
        --lookVec 200
        --lookPst 10
        --pstEfSearch 20
        --vecEfSearch 200
        --gb 16
        --qbs 256
)


add_test(NAME test_out_mem_search_sift10m COMMAND test_out_mem_search
        -b /home/xuyifei/ann_data/sift10m/sift10m_base.fbin
        --base_vector_type float
        --index_prefix /data1/xuyifei/ann_data/bi_index_data/rpq_sift10m
        --disType l2
        --query /home/xuyifei/ann_data/sift10m/sift10m_query.fbin
        --groundtruth /home/xuyifei/ann_data/sift10m/sift10m_groundtruth.ibin
        --topk 100
        --lookVec 200
        --lookPst 20
        --pstEfSearch 40
        --vecEfSearch 200
        --gb 16
        --qbs 256
)


add_test(NAME test_build_subgroup_sift100m COMMAND test_build_subgroup
        -b /home/xuyifei/ann_data/sift100m/base.fbin
        --base_vector_type float
        --index_prefix /home/xuyifei/projects/bi_index/test_data/rpq_sift100m
        -e 1000
        -t 4
        -i 25
        --efConstruction 200
        --distType l2
        --degree 32
)
add_test(NAME test_graph_builder_sift100m COMMAND test_graph_builder
        -b /home/xuyifei/ann_data/sift100m/base.fbin
        --base_vector_type float
        --index_prefix /home/xuyifei/projects/bi_index/test_data/rpq_sift100m
        --degree 32
        --distType l2
        --efConstruction 100)

add_executable(verify_delta_encoding verify_delta_encoding.cu ${SOURCE_FILES})
add_test(NAME verify_delta_encoding COMMAND verify_delta_encoding)
#set_tests_properties(verify_delta_encoding PROPERTIES CONFIGURATIONS Release)

add_executable(test_math test_math.cpp ${SOURCE_FILES})
add_test(NAME test_math COMMAND test_math)

add_executable(test_compress_graph test_compress_graph.cpp ${SOURCE_FILES})
#target_compile_options(test_compress_graph PRIVATE
#        -fsanitize=address
#        -g
#        -fno-omit-frame-pointer
#)
#target_link_options(test_compress_graph PRIVATE
#        -fsanitize=address
#)
add_test(NAME test_compress_graph_sift1m COMMAND test_compress_graph
        --base /home/xuyifei/ann_data/sift1m/base.fbin
        --base_vector_type float
        --index_prefix /home/xuyifei/projects/bi_index/test_data/rpq_sift1m
        --disType l2
        --query /home/xuyifei/ann_data/sift1m/sift1m_query.fbin
        --groundtruth /home/xuyifei/ann_data/sift1m/sift1m_groundtruth.ibin
        --lookCls 2
        --topk 100
        --lookVec 200
        --efSearch 200
)
#set_tests_properties(test_compress_graph_sift1m PROPERTIES
#        ENVIRONMENT "ASAN_OPTIONS=verify_asan_link_order=1:detect_stack_use_after_return=1:check_initialization_order=1"
#)
add_executable(verify_graph_pruning verify_graph_pruning.cu ${SOURCE_FILES})
add_test(NAME verify_graph_pruning COMMAND verify_graph_pruning)

add_executable(test_graph_search_distance test_graph_search_distance.cpp ${SOURCE_FILES})
target_link_libraries(test_graph_search_distance PRIVATE Python::Python)
target_include_directories(test_graph_search_distance PRIVATE ${Python_INCLUDE_DIRS} ${NUMPY_INCLUDE_DIR})

add_test(NAME test_graph_search_distance COMMAND test_graph_search_distance)

add_executable(test_lru_cache test_lru_cache.cpp ${SOURCE_FILES})
add_test(NAME test_lru_cache COMMAND test_lru_cache)

add_executable(verify_recall_pstlook verify_recall_pstlook.cu ${SOURCE_FILES})
add_executable(test_updatable_priority_queue test_updatable_priority_queue.cpp ${SOURCE_FILES})
add_test(NAME test_updatable_priority_queue COMMAND test_updatable_priority_queue)

add_executable(test_random_utils test_random_utils.cpp ${SOURCE_FILES})
add_test(NAME test_random_utils COMMAND test_random_utils)

add_executable(test_rabitq test_rabitq.cu ${SOURCE_FILES})
add_test(NAME test_rabitq_sift1m COMMAND test_rabitq
        --base /home/xuyifei/ann_data/sift1m/base.fbin
        --base_vector_type float
        --query /home/xuyifei/ann_data/sift1m/sift1m_query.fbin
        --groundtruth /home/xuyifei/ann_data/sift1m/sift1m_groundtruth.ibin
        --index_prefix /home/xuyifei/projects/bi_index/test_data/rabitq_sift1m
        --nCls 2000 --lookCls 300 --lookVec 400
)

add_executable(verify_adaq verify_adaQ.cpp ${SOURCE_FILES})

add_executable(test_graph_search_path test_graph_search_path.cu ${SOURCE_FILES})
add_test(NAME test_graph_search_path COMMAND test_graph_search_path)

add_executable(test_large_kmeans test_large_kmeans.cu ${SOURCE_FILES})


add_test(NAME test_final_build COMMAND /home/xuyifei/projects/bi_index/cmake-build-release/src/final_build build
    --data /data1/xuyifei/ann_data/sift100m/base.fbin
    --index /data1/xuyifei/ann_data/bi_index_data/final_sift100m/index1.bin
    --vec-type float
    --dist-type l2
    --n-graph 80
    --ele-per-postlist 50000
    --out-degree 64
    --dev-list 0,1,2,3
)

add_executable(test_parallel test_parallel.cpp ${SOURCE_FILES})