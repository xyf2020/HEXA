//
// Created by xuyifei on 25-5-8.
//
#include <iostream>
#include "file_vector_reader.h"
#include "definition_list.h"
#include "common_utils.h"
#include "build_pq.cuh"
#include "scan_apq_gpu.cuh"
#include "rabitq.cuh"
#include "scan_pq_gpu.cuh"
#include "evaluator.h"
#include "scan_rapq_gpu.cuh"
#include "graph_builder.cuh"
#include "build_rpq.cuh"
#include "in_mem_ivf_graph_searcher.cuh"
#include "final.h"

#define BI_INDEX_BUILD_POSTLIST_CUH_DEBUG

#include "build_postlist.cuh"

#undef BI_INDEX_BUILD_POSTLIST_CUH_DEBUG

#include "postlist_searcher.h"
#include "reader.h"
#include "elias_fano_compressor.h"
#include "build_ep_for_clsgraph.cuh"

int main() {
    std::cout << "hello world" << std::endl;
    return 0;
}