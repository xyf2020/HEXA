//
// Created by xuyifei on 25-11-14.
//
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <stack>
#include <queue>
#include <stdexcept>
#include "final.h"
#include "cuda_utils.cuh"

namespace final_ns {
//   gridDim (n_sm)  blockDim (32,32)
    __global__ void
    count_residual(unsigned n, const unsigned *__restrict__ values, const unsigned *__restrict__ offsets,
                   unsigned long long *__restrict__ result) {
        constexpr unsigned MAX_SMEM = 12 * 1024;
        constexpr unsigned MAX_LOCAL = 16;
        __shared__ __align__(8) unsigned sh_cnt[MAX_SMEM]; // 从MAX_LOCAL+1开始，最大MAX_LOCAL+MAX_SMEM
        unsigned lc_cnt[MAX_LOCAL] = {0}; // 从1开始，最大MAX_LOCAL
        unsigned tid = threadIdx.x + threadIdx.y * blockDim.x;
        unsigned gid = blockIdx.x * blockDim.x * blockDim.y + tid;
        for (unsigned i = tid; i < MAX_SMEM; i += blockDim.x * blockDim.y) {
            sh_cnt[i] = 0;
        }
        __syncthreads();
        for (unsigned i = gid; i < n; i += gridDim.x * blockDim.x * blockDim.y) {
            unsigned st = offsets[i] + 1, ed = offsets[i + 1];
            for (unsigned j = st; j < ed; ++j) {
                if(values[j]<=values[j-1] || values[j]>=n){
                    printf("ERR! %d: %d, %d\n",i,values[j-1],values[j]);
                }
                unsigned gap = values[j] - values[j - 1];
                if (gap == 0) {printf("!"); continue; }
                if (gap <= MAX_LOCAL) {
                    if (lc_cnt[gap - 1] < 255) {
                        ++lc_cnt[gap - 1];
                    } else {
                        lc_cnt[gap - 1] = 0;
                        atomicAdd(&result[gap], 256ull);
                    }
                } else if (gap <= MAX_LOCAL + MAX_SMEM) {
                    if (atomicInc(&sh_cnt[gap - MAX_LOCAL - 1], (~0u) - 2) == ((~0u) - 2)) {
                        atomicAdd(&result[gap], ((~0ull) - 2ull));
                    }
                } else {
                    atomicAdd(&result[gap], 1ull);
                }
            }
        }
        __syncthreads();
        for (unsigned i = tid; i < MAX_SMEM; i += blockDim.x * blockDim.y) {
            if (sh_cnt[i]) {
                atomicAdd(result + i + MAX_LOCAL + 1, sh_cnt[i]);
                sh_cnt[i] = 0;
            }
        }
        __syncthreads();
        auto sh_cnt_size_t = (unsigned long long *) sh_cnt;
#pragma unroll
        for (unsigned i = 0; i < MAX_LOCAL; ++i) {
            size_t c = lc_cnt[i];
#pragma unroll
            for (unsigned lane_mask = 16; lane_mask; lane_mask >>= 1) {
                c += __shfl_down_sync(~0u, c, lane_mask, 32);
            }
            if (threadIdx.x == 0) {
                atomicAdd(sh_cnt_size_t + i, c);
            }
        }
        __syncthreads();
        for (unsigned i = tid; i < MAX_LOCAL; i += blockDim.x * blockDim.y) {
            if (sh_cnt_size_t[i]) {
                atomicAdd(result + i + 1, sh_cnt_size_t[i]);
            }
        }
    }

    Compressor::Compressor(const std::string &indexFilename, const vector<unsigned> &dev_list) {
        this->indexFilename = indexFilename;
        std::ifstream in(indexFilename, std::ios::binary);
        auto read = [&in](auto &x) {
            in.read((char *) &x, sizeof(x));
        };
        read(nGraph);
        align16_nGraph = NUM_ITER(nGraph, 16) * 16;
        read(n);
        read(dim);
        read(out_degree);
        read(n_total_postlist);
        int is_compressed;
        read(is_compressed);
        if (is_compressed != 0) {
            std::cerr << "Errr" << std::endl;
            std::terminate();
        }
        unsigned maxGraphSize = 0;
        graph_to_node_offset.resize(nGraph + 1);
        graph_to_node_offset[0] = 0;
        for (unsigned i = 0; i < nGraph; ++i) {
            unsigned t;
            read(t);
            maxGraphSize = std::max(t, maxGraphSize);
            graph_to_node_offset[i + 1] = graph_to_node_offset[i] + t;
        }

        vector<cudaStream_t> streams(dev_list.size());
        vector<unsigned long long *> dev_cnt_list(dev_list.size());
        vector<unsigned *> dev_adj_values_list(dev_list.size());
        vector<unsigned *> dev_adj_offsets_list(dev_list.size());
        vector<unsigned> n_sm_list(dev_list.size());
        for (unsigned i = 0; i < dev_list.size(); ++i) {
            CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_list[i]));
            CHECK_CUDA_RETURN_CODE(cudaStreamCreate(&streams[i]));
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&dev_cnt_list[i], sizeof(size_t) * (maxGraphSize + 100)));
            CHECK_CUDA_RETURN_CODE(
                    cudaMemsetAsync(dev_cnt_list[i], 0, sizeof(size_t) * (maxGraphSize + 100), streams[i]));
            CHECK_CUDA_RETURN_CODE(
                    cudaMalloc(&dev_adj_values_list[i], sizeof(unsigned) * (maxGraphSize + 100) * out_degree));
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&dev_adj_offsets_list[i], sizeof(unsigned) * (maxGraphSize + 100)));
            cudaDeviceProp prop;
            cudaGetDeviceProperties(&prop, dev_list[i]);
            n_sm_list[i] = prop.multiProcessorCount;
        }

        n_postlist_per_graph.resize(nGraph);
        in.read((char *) n_postlist_per_graph.data(), sizeof(unsigned) * nGraph);
        nodes.resize(n);
        in.read((char *) nodes.data(), sizeof(unsigned) * n);

        graphCentroids = (float *) aligned_alloc(64, nGraph * dim * sizeof(float));
        in.read((char *) graphCentroids, sizeof(float) * nGraph * dim);
//            adjs.resize(nGraph);
        adjValues.resize(nGraph);
        adjOffsets.resize(nGraph);
        size_t tmp_c = 0;
        for (unsigned i = 0; i < nGraph; ++i) {
            adjOffsets[i].resize(graph_to_node_offset[i + 1] - graph_to_node_offset[i] + 1);
            in.read((char *) adjOffsets[i].data(), sizeof(unsigned) * adjOffsets[i].size());
            adjValues[i].resize(adjOffsets[i].back());
            in.read((char *) adjValues[i].data(), adjValues[i].size() * sizeof(unsigned));
            tmp_c += adjOffsets[i].back();
            unsigned q = i % dev_list.size();
            CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_list[q]));
            CHECK_CUDA_RETURN_CODE(
                    cudaMemcpyAsync(dev_adj_values_list[q], adjValues[i].data(), adjValues[i].size() * sizeof(unsigned),
                                    cudaMemcpyHostToDevice, streams[q]));
            CHECK_CUDA_RETURN_CODE(
                    cudaMemcpyAsync(dev_adj_offsets_list[q], adjOffsets[i].data(),
                                    sizeof(unsigned) * adjOffsets[i].size(), cudaMemcpyHostToDevice, streams[q])
            );
            count_residual<<<n_sm_list[q], dim3(32, 32), 0, streams[q]>>>(
                    graph_to_node_offset[i + 1] - graph_to_node_offset[i], dev_adj_values_list[q],
                    dev_adj_offsets_list[q], dev_cnt_list[q]);
        }
        vector<size_t *> hst_cnt_list(dev_list.size());
        for (unsigned i = 0; i < dev_list.size(); ++i) {
            CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_list[i]));
            CHECK_CUDA_RETURN_CODE(cudaMallocHost(&hst_cnt_list[i], sizeof(size_t) * (maxGraphSize + 100)));
            CHECK_CUDA_RETURN_CODE(
                    cudaMemcpyAsync(hst_cnt_list[i], dev_cnt_list[i], sizeof(size_t) * (maxGraphSize + 100),
                                    cudaMemcpyDeviceToHost, streams[i]));
        }

        std::cout << "average out degree: " << tmp_c / n << std::endl;
        eps_by_sec_graph.resize(nGraph * nGraph);
        in.read((char *) eps_by_sec_graph.data(), eps_by_sec_graph.size() * sizeof(unsigned));
        unsigned t;
        read(t);
        eps_by_sec_graph_pst_linear.resize(t);
        in.read((char *) eps_by_sec_graph_pst_linear.data(), sizeof(unsigned) * t);
        in.read((char *) &t, 1);
        if (!in.eof()) {
            throw std::runtime_error("this should end here");
        }
        for (unsigned i = 0; i < dev_list.size(); ++i) {
            CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_list[i]));
            CUDA_SYNC_STREAM(streams[i]);
        }
        for (unsigned i = 1; i < dev_list.size(); ++i) {
            for (unsigned j = 0; j < maxGraphSize; ++j) {
                hst_cnt_list[0][j] += hst_cnt_list[i][j];
            }
        }
        if (hst_cnt_list[0][0]) {
            std::cerr << "ERRRRRR";
            std::terminate();
        }
        // 下面构建霍夫曼树
        struct HNode {
            unsigned val;
            unsigned left, right;

            HNode() : left(~0u), right(~0u), val(~0u) {}
        };
        std::priority_queue<std::pair<size_t, unsigned>, std::vector<std::pair<size_t, unsigned >>, std::greater<std::pair<size_t, unsigned >>> pq;
        vector<HNode> hNodes((maxGraphSize + 1) * 2);
        unsigned maxDiff = 0;
        unsigned tp = 0;
        for (unsigned i = 0; i < maxGraphSize + 1; ++i) {
            if (hst_cnt_list[0][i]) {
                hNodes[tp].val = i;
                pq.emplace(hst_cnt_list[0][i], tp);
                ++tp;
                maxDiff = i;
            }
        }
        while (pq.size() > 1) {
            auto y = pq.top();
            pq.pop();
            auto x = pq.top();
            pq.pop();
            hNodes[tp].left = x.second; // 左0 右1
            hNodes[tp].right = y.second;
            pq.emplace(x.first + y.first, tp);
            ++tp;
        }
        vector<uint64_t> diff2code(maxDiff + 1);
        vector<unsigned> diff2codeLen(maxDiff + 1);
        for (unsigned i = 0; i <= maxDiff; ++i) {
            diff2code[i] = 0u;
            diff2codeLen[i] = 0u;
        }
        // 下面开始构建易于查询使用的霍夫曼树
        unsigned root = pq.top().second;
        if (hNodes[root].left == ~0u && hNodes[root].right == ~0u && hNodes[root].val != ~0u) {
            diff2code[hNodes[root].val] = 0u;
            diff2codeLen[hNodes[root].val] = 1u;
        } else {
            struct Item {
                unsigned node;
                uint64_t code;
                unsigned depth;
            };
            std::stack<Item> st;
            st.push({root, 0u, 0u});
            while (!st.empty()) {
                Item it = st.top();
                st.pop();
                unsigned node = it.node;
                if (hNodes[node].left == ~0u && hNodes[node].right == ~0u && hNodes[node].val != ~0u) {
                    diff2code[hNodes[node].val] = it.code;
                    diff2codeLen[hNodes[node].val] = it.depth;
                } else {
                    if (hNodes[node].right != ~0u)
                        st.push({hNodes[node].right, it.code | (uint64_t(1) << it.depth), it.depth + 1});
                    if (hNodes[node].left != ~0u) st.push({hNodes[node].left, it.code, it.depth + 1});
                }
            }
        }
        {
            unsigned mi = ~0u;
            unsigned t = 0, mx = 0;
            size_t s = 0;
            double exp_bits = 0;
            for (unsigned i = 0; i <= maxDiff; ++i) {
                if (diff2codeLen[i]) {
                    ++t;
                    mi = std::min(diff2codeLen[i], mi);
                    mx = std::max(diff2codeLen[i], mx);
                    s += diff2codeLen[i];
                    exp_bits += hst_cnt_list[0][i] * diff2codeLen[i] / (double) pq.top().first;
                }
            }
            std::cout << "#differ: " << t << ", avg bits: " << (double) s / t << ", max bits: " << mx << ", min bits: "
                      << mi << ", exp bits: " << exp_bits << std::endl;
        }
        {
            std::vector<unsigned> id_map(hNodes.size(), ~0u);
            hufNodes.clear();
            directs.resize(1u << N_DIRECT_MAP);
            auto is_leaf_node = [&](unsigned nid) -> bool {
                return hNodes[nid].left == ~0u && hNodes[nid].right == ~0u && hNodes[nid].val != ~0u;
            };
            std::vector<uint8_t> direct_is_leaf(1u << N_DIRECT_MAP, 0);
            std::vector<unsigned> direct_go_back(1u << N_DIRECT_MAP, 0);
            std::vector<unsigned> direct_value(1u << N_DIRECT_MAP, 0);
            std::vector<unsigned> direct_left(1u << N_DIRECT_MAP, ~0u);
            std::vector<unsigned> direct_right(1u << N_DIRECT_MAP, ~0u);
            for (unsigned pfx = 0; pfx < (1u << N_DIRECT_MAP); ++pfx) {
                unsigned nid = root;
                unsigned depth = 0;
                while (depth < N_DIRECT_MAP && !is_leaf_node(nid)) {
                    unsigned bit = (pfx >> depth) & 1u;
                    nid = bit ? hNodes[nid].right : hNodes[nid].left;
                    ++depth;
                }
                if (is_leaf_node(nid)) {
                    direct_is_leaf[pfx] = 1;
                    direct_go_back[pfx] = N_DIRECT_MAP - depth;
                    direct_value[pfx] = hNodes[nid].val;
                } else {
                    direct_is_leaf[pfx] = 0;
                    unsigned lc = hNodes[nid].left;
                    unsigned rc = hNodes[nid].right;
                    direct_left[pfx] = lc;
                    direct_right[pfx] = rc;
                }
            }
            std::function<unsigned(unsigned)> build_needed = [&](unsigned nid) -> unsigned {
                if (id_map[nid] != ~0u) return id_map[nid];
                final_ns::HufNode nd{};
                unsigned idx = (unsigned) hufNodes.size();
                if (is_leaf_node(nid)) {
                    nd.is_leaf = 1;
                    nd.leaf.value = hNodes[nid].val;
                    hufNodes.emplace_back(nd);
                    id_map[nid] = idx;
                    return idx;
                } else {
                    nd.is_leaf = 0;
                    nd.non_leaf.right = 0;
                    hufNodes.emplace_back(nd);
                    id_map[nid] = idx;
                    unsigned li = build_needed(hNodes[nid].left);
                    unsigned ri = build_needed(hNodes[nid].right);
                    if (li != idx + 1) {
                        throw std::runtime_error("Huf left adjacency violated");
                    }
                    hufNodes[idx].non_leaf.right = ri;
                    return idx;
                }
            };
            for (unsigned pfx = 0; pfx < (1u << N_DIRECT_MAP); ++pfx) {
                if (!direct_is_leaf[pfx]) {
                    build_needed(direct_left[pfx]);
                    build_needed(direct_right[pfx]);
                }
            }
            for (unsigned pfx = 0; pfx < (1u << N_DIRECT_MAP); ++pfx) {
                final_ns::HufDirectNode dn{};
                if (direct_is_leaf[pfx]) {
                    dn.is_leaf = 1;
                    dn.leaf.go_back = direct_go_back[pfx];
                    dn.leaf.value = direct_value[pfx];
                } else {
                    dn.is_leaf = 0;
                    dn.non_leaf.left = id_map[direct_left[pfx]];
                    dn.non_leaf.right = id_map[direct_right[pfx]];
                }
                directs[pfx] = dn;
            }
        }
#ifdef DEBUG
        { // test only
            auto check_is_leaf = [&](const final_ns::HufNode &nd) -> bool { return nd.is_leaf != 0; };
            auto max_node_index = (unsigned) hufNodes.size();
            for (unsigned i = 0; i < max_node_index; ++i) {
                const auto &node = hufNodes[i];
                if (!check_is_leaf(node)) {
                    unsigned left_idx = i + 1;
                    unsigned right_idx = node.non_leaf.right;
                    if (left_idx >= max_node_index) {
                        throw std::runtime_error("compact Huf: left child out of range");
                    }
                    if (right_idx >= max_node_index) {
                        throw std::runtime_error("compact Huf: right child out of range");
                    }
                }
            }
            for (unsigned pfx = 0; pfx < (1u << N_DIRECT_MAP); ++pfx) {
                const auto &dn = directs[pfx];
                if (dn.is_leaf) {
                    if (dn.leaf.go_back > N_DIRECT_MAP) {
                        throw std::runtime_error("directs: go_back exceeds N_DIRECT_MAP");
                    }
                } else {
                    unsigned l = (unsigned) dn.non_leaf.left;
                    unsigned r = (unsigned) dn.non_leaf.right;
                    if (l >= max_node_index || r >= max_node_index) {
                        throw std::runtime_error("directs: child index out of range");
                    }
                }
            }
            auto get_bit = [&](uint64_t code, unsigned i) -> unsigned { return (code >> i) & 1u; };
            auto make_pfx = [&](uint64_t code, unsigned len) -> unsigned {
                if (len < N_DIRECT_MAP) {
                    code |= (code << len);
                }
                return code & ((1u << N_DIRECT_MAP) - 1u);
            };
            auto decode_one = [&](uint64_t code, unsigned len, unsigned &out_val, unsigned &consumed) {
                unsigned pfx = make_pfx(code, len);
                const auto &dn = directs[pfx];
                if (dn.is_leaf) {
                    out_val = (unsigned) dn.leaf.value;
                    consumed = N_DIRECT_MAP - (unsigned) dn.leaf.go_back;
                    return;
                } else {
                    unsigned i = N_DIRECT_MAP;
                    consumed = N_DIRECT_MAP;
                    unsigned b = (i < len) ? get_bit(code, i) : 0u;
                    unsigned cur = (b == 0) ? (unsigned) dn.non_leaf.left : (unsigned) dn.non_leaf.right;
                    ++consumed;
                    ++i;
                    while (!hufNodes[cur].is_leaf) {
                        b = (i < len) ? get_bit(code, i) : 0u;
                        if (b == 0) {
                            cur = cur + 1;
                        } else {
                            cur = (unsigned) hufNodes[cur].non_leaf.right;
                        }
                        ++consumed;
                        ++i;
                    }
                    out_val = (unsigned) hufNodes[cur].leaf.value;
                    return;
                }
            };
            for (unsigned v = 0; v <= maxDiff; ++v) {
                if (diff2codeLen[v]) {
                    uint64_t code = diff2code[v];
                    unsigned len = diff2codeLen[v];
                    unsigned out_val = ~0u;
                    unsigned consumed = 0;
                    decode_one(code, len, out_val, consumed);
                    if (out_val != v) {
                        throw std::runtime_error("decode validation: wrong value");
                    }
                    if (consumed != len) {
                        throw std::runtime_error("decode validation: wrong length");
                    }
                }
            }
        }
#endif
        compressedAdj.resize(nGraph);
        compressedOffset.resize(nGraph);
#pragma omp parallel for schedule(dynamic)
        for (unsigned g = 0; g < nGraph; ++g) {
            auto &values = adjValues[g];
            auto &offsets = adjOffsets[g];
            unsigned n_rows = (unsigned) offsets.size() - 1u;
            compressedAdj[g].clear();
            compressedOffset[g].resize(n_rows + 1u);
            for (unsigned r = 0; r < n_rows; ++r) {
                compressedOffset[g][r] = (unsigned) compressedAdj[g].size();
                unsigned st = offsets[r];
                unsigned ed = offsets[r + 1];
                unsigned len = ed - st;
                uint32_t header = 0u;
                if (len) {
                    uint32_t first_val = values[st] & ((1u << 25u) - 1u);
                    header = ((uint32_t) (len - 1u) << 25u) | first_val;
                }
                compressedAdj[g].push_back(header);
                uint32_t cur_byte = 0u;
                unsigned bit_pos = 0u;
                if (len > 1u) {
                    for (unsigned j = st + 1; j < ed; ++j) {
                        unsigned delta = values[j] - values[j - 1];
                        uint64_t code = diff2code[delta];
                        unsigned clen = diff2codeLen[delta];
                        for (unsigned i = 0; i < clen; ++i) {
                            unsigned bit = (code >> i) & 1u;
                            cur_byte |= (uint32_t) (bit << bit_pos);
                            ++bit_pos;
                            if (bit_pos == 32u) {
                                uint32_t pack = (uint32_t) cur_byte;
                                compressedAdj[g].push_back(pack);
                                cur_byte = 0u;
                                bit_pos = 0u;
                            }
                        }
                    }
                }
                if (bit_pos) {
                    uint32_t pack = (uint32_t) cur_byte;
                    compressedAdj[g].push_back(pack);
                }
            }
            compressedOffset[g][n_rows] = (unsigned) compressedAdj[g].size();
        }
 #ifdef DEBUG
#pragma omp parallel for
        for (unsigned g = 0; g < nGraph; ++g) {
            const auto &values = adjValues[g];
            const auto &offsets = adjOffsets[g];
            const auto &cvals = compressedAdj[g];
            const auto &coffs = compressedOffset[g];
            unsigned n_rows = (unsigned) offsets.size() - 1u;
            for (unsigned r = 0; r < n_rows; ++r) {
                unsigned st = offsets[r];
                unsigned ed = offsets[r + 1];
                unsigned len = ed - st;
                const unsigned *p = cvals.data() + coffs[r];
                unsigned header = p[0];
                unsigned nb0 = header & ((1u << 25u) - 1u);
                unsigned n_follow = header >> 25u;
                ++p;
                vector<unsigned> dec;
                dec.reserve(len);
                if (len) {
                    dec.push_back(nb0);
                    unsigned start = nb0;
                    if (n_follow) {
                        uint64_t cur_word = (uint64_t) p[0] | (((uint64_t) p[1]) << 32u);
                        unsigned cur_valid_bits = 64;
                        unsigned next_word = 2;
                        auto next_bit = [&]() {
                            uint8_t ans = cur_word & 1;
                            cur_word >>= 1;
                            if ((--cur_valid_bits) <= 32) {
                                cur_word |= ((uint64_t) (p[next_word++])) << cur_valid_bits;
                                cur_valid_bits+=32;
                            }
                            return ans;
                        };
                        for (unsigned i = 0; i < n_follow; ++i) {
                            unsigned nb;
                            auto dNode = directs[cur_word & ((1 << N_DIRECT_MAP) - 1u)];
                            if (dNode.is_leaf) {
                                cur_word = cur_word >> (N_DIRECT_MAP - dNode.leaf.go_back);
                                cur_valid_bits -= (N_DIRECT_MAP - dNode.leaf.go_back);
                                if (cur_valid_bits <= 32) {
                                    cur_word |= ((uint64_t) (p[next_word++])) << cur_valid_bits;
                                    cur_valid_bits+=32;
                                }
                                nb = (unsigned) dNode.leaf.value;
                            } else {
                                cur_word = cur_word >> N_DIRECT_MAP;
                                cur_valid_bits -= N_DIRECT_MAP;
                                if (cur_valid_bits <= 32) {
                                    cur_word |= ((uint64_t) (p[next_word++])) << cur_valid_bits;
                                    cur_valid_bits+=32;
                                }
                                unsigned node_idx;
                                if (next_bit()) {
                                    node_idx = (unsigned) dNode.non_leaf.right;
                                } else {
                                    node_idx = (unsigned) dNode.non_leaf.left;
                                }
                                auto hNode = hufNodes[node_idx];
                                while (!hNode.is_leaf) {
                                    if (next_bit()) {
                                        node_idx = (unsigned) hNode.non_leaf.right;
                                    } else {
                                        node_idx++;
                                    }
                                    hNode = hufNodes[node_idx];
                                }
                                nb = (unsigned) hNode.leaf.value;
                            }
                            nb += start;
                            start = nb;
                            dec.push_back(nb);
                        }
                    }
                }
                if (dec.size() != len) {
                    throw std::runtime_error("decode validate length mismatch");
                }
                for (unsigned j = 0; j < len; ++j) {
                    if (dec[j] != values[st + j]) {
                        std::cout<<g<<" "<<r<<" "<<j<<" "<<dec[j]<<" "<<values[st+j]<<" "<<len<<std::endl;
                        throw std::runtime_error("decode validate value mismatch");
                    }
                }
            }
        }
     #endif
        unsigned long long total_bytes = 0ull;
        for (unsigned g = 0; g < nGraph; ++g) {
            total_bytes += (unsigned long long) compressedAdj[g].size() * 4ull;
        }
        std::cout << "compressedAdj total size: " << total_bytes << " bytes" << std::endl;
        for (unsigned i = 0; i < dev_list.size(); ++i) {
            CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_list[i]));
            CUDA_FREE_HOST_ALL(hst_cnt_list[i]);
            CUDA_FREE_ALL(dev_cnt_list[i], dev_adj_values_list[i], dev_adj_offsets_list[i]);
            CHECK_CUDA_RETURN_CODE(cudaStreamDestroy(streams[i]));
        }
    }

    void Compressor::saveIndex(const std::string &outFilename) {
        std::ofstream out(outFilename, std::ios::binary);
        if (!out) {
            std::cerr << "bad file" << std::endl;
            return;
        }
        auto write = [&](auto &&x) {
            out.write((const char *) &x, sizeof(x));
        };
        write(nGraph);
        write(n);
        write(dim);
        write(out_degree);
        write(n_total_postlist);
        write((int) 1); // 1 for final compressor
        for (unsigned i = 0; i < nGraph; ++i) {
            write((unsigned) (graph_to_node_offset[i + 1] - graph_to_node_offset[i]));
        }
        out.write((char *) n_postlist_per_graph.data(), sizeof(unsigned) * nGraph);
        out.write((char *) nodes.data(), sizeof(unsigned) * n);
        out.write((char *) graphCentroids, sizeof(float) * dim * nGraph);
        for (unsigned g = 0; g < nGraph; ++g) {
            out.write((char *) compressedOffset[g].data(), sizeof(unsigned) * (compressedOffset[g].size()));
            out.write((char *) compressedAdj[g].data(), sizeof(unsigned) * (compressedAdj[g].size()));
        }
        out.write((char *) eps_by_sec_graph.data(), sizeof(unsigned) * nGraph * nGraph);
        write((unsigned) eps_by_sec_graph_pst_linear.size());
        out.write((char *) eps_by_sec_graph_pst_linear.data(), sizeof(unsigned) * eps_by_sec_graph_pst_linear.size());
        //  下面保存霍夫曼树
        unsigned directs_size = (unsigned) directs.size();
        unsigned hufnodes_size = (unsigned) hufNodes.size();
        write(directs_size);
        out.write((const char *) directs.data(), sizeof(final_ns::HufDirectNode) * directs.size());
        write(hufnodes_size);
        out.write((const char *) hufNodes.data(), sizeof(final_ns::HufNode) * hufNodes.size());
    }
}
