add_executable(test_file_vector_reader test_file_vector_reader.cpp ${SOURCE_FILES})
add_test(NAME test_file_vector_reader COMMAND test_file_vector_reader --base /home/xuyifei/ann_data/bigann1b/base.1B.u8bin --vector_type uint8 -m 10000)

add_executable(test_kmeans test_kmeans.cu ${SOURCE_FILES})
add_test(NAME test_kmeans COMMAND test_kmeans --base /home/xuyifei/ann_data/sift1m/base.fbin --vector_type float -k 100)

add_executable(test_compute_utils test_compute_utils.cu ${SOURCE_FILES})
add_test(NAME test_compute_utils COMMAND test_compute_utils)

add_executable(test_pq test_pq.cu ${SOURCE_FILES})
add_test(NAME test_pq COMMAND test_pq -b /home/xuyifei/ann_data/sift10m/sift10m_base.fbin -q /home/xuyifei/ann_data/sift10m/sift10m_query.fbin --base_vector_type float --distType l2 --byte_per_vec 32 --index_prefix /home/xuyifei/projects/bi_index/test_data/sift10m)

add_executable(test_permute test_permute.cu )
add_test(NAME test_permute COMMAND test_permute)