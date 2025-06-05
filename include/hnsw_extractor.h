//
// Created by xuyifei on 25-5-30.
//

#ifndef BI_INDEX_HNSW_EXTRACTOR_H
#define BI_INDEX_HNSW_EXTRACTOR_H

#include <stdint.h>
#include <limits>
#include <string>
#include <fstream>
#include <cassert>
#include <atomic>
#include <algorithm>
#include "hnswlib.h"

using std::string;

class AdjacencyExtractor {
    int n;
    size_t fileSize;
    size_t size_links_level0_, offsetData_, offsetLevel0_, label_offset_, max_elements_;
    size_t size_data_per_element_;
    size_t size_links_per_element_;
    size_t M_{0};
    size_t maxM_{0};
    size_t maxM0_{0};
    size_t ef_construction_{0};
    size_t ef_{0};
    uint32_t enterpoint_node_;
    double mult_{0.0};
    int maxlevel_{0};
    const string filename;

    // return the number of node
    int readHeader(std::ifstream &input) {
        using hnswlib::readBinaryPOD;
        std::atomic<size_t> cur_element_count;
        input.seekg(0, input.end);
        fileSize = input.tellg();
        input.seekg(0, input.beg);

        readBinaryPOD(input, offsetLevel0_);
        readBinaryPOD(input, max_elements_);
        readBinaryPOD(input, cur_element_count);
        assert(max_elements_ < (size_t) std::numeric_limits<int>::max());
        assert(max_elements_ == cur_element_count.load());
        readBinaryPOD(input, size_data_per_element_);
        readBinaryPOD(input, label_offset_);
        readBinaryPOD(input, offsetData_);
        readBinaryPOD(input, maxlevel_);
        readBinaryPOD(input, enterpoint_node_);
        readBinaryPOD(input, maxM_);
        readBinaryPOD(input, maxM0_);
        readBinaryPOD(input, M_);
        readBinaryPOD(input, mult_);
        readBinaryPOD(input, ef_construction_);
        return max_elements_;
    }

public:

    AdjacencyExtractor(const string &filename) : filename(filename) {
        std::ifstream input(filename, std::ios::binary);
        n = readHeader(input);
    }

    int getN() const {
        return n;
    }

    int getM() const {
        return this->maxM0_;
    }

    // ans size (n,M)
    // 注意每一行不一定被填满，尾部可能有空，用-1填充
    void extractLevel0(int * const adj) {
        std::ifstream input(filename, std::ios::binary);
        n=readHeader(input);
        assert(adj);
        int *tmp = (int *) malloc(size_data_per_element_);
        auto pos = input.tellg();
        std::vector<int> label2InterId(n, -1), interId2Label(n, -1);
        for (size_t i = 0; i < n; ++i) {
            input.read((char *) tmp, size_data_per_element_);
            int label = *((int *) (((char *) tmp) + label_offset_));
            assert(label2InterId[label] == -1);
            assert(interId2Label[i] == -1);
            label2InterId[label] = i;
            interId2Label[i] = label;
        }
        input.seekg(pos, std::ios::beg);
        size_t totalEmpty = 0;
        int M=maxM0_;
        for (size_t i = 0; i < n; ++i) {
            input.read((char *) tmp, size_data_per_element_);
            int curM = *((unsigned short int *) tmp);
            if (curM <= 2) {
                std::cerr << i << " " << curM << std::endl;
                assert(false);
            }
            int *a = adj + interId2Label[i] * M;
            for (int j = 0; j < curM; ++j) {
                a[j] = interId2Label[tmp[1 + j]];
                assert(a[j]<n);
            }
            for (int j = curM; j < maxM0_; ++j) {
                a[j] = -1;
            }
            totalEmpty += maxM0_ - curM;
        }
        std::cout << "total empty label: " << totalEmpty << std::endl;
        free(tmp);
    }
};

#endif //BI_INDEX_HNSW_EXTRACTOR_H
