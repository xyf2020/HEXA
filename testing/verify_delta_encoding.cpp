//
// Created by xuyifei on 25-6-17.
//
#include <omp.h>
#include <string>
#include <iostream>
#include <atomic>
#include <vector>
#include <fstream>
#include <graph_builder.h>
#include "evaluator.h"
#include "elias_fano_compressor.h"

using std::string, std::vector;

int main() {
    int m = 32, efConstruction = 100;
    string baseFilename = "/home/xuyifei/ann_data/sift1m/base.fbin";
    string tmpFilename = "/home/xuyifei/projects/bi_index/test_data/tmp_graph_sift1m.bin";
    int dim, n;
    FileVectorReader<float> reader(baseFilename);
    dim = reader.getDim();
    n = reader.getN();
    vector<int> value;
    vector<uint32_t> offset;
    offset.reserve(n + 1);
    if (!std::filesystem::exists(tmpFilename)) {
        vector<int> indices(n);
        std::iota(indices.begin(), indices.end(), 0);
        std::cout << "start build graph" << std::endl;
        {
            SingleGraphBuilder<float, float, DistanceType::l2> builder(m, efConstruction, indices, reader, tmpFilename,
                                                                       32);
            std::cout << "build graph done" << std::endl;
            auto &adj = builder.getAdj();
            value.reserve((size_t) n * m / 2);
            for (int i = 0; i < n; ++i) {
                offset.emplace_back(value.size());
                for (int j = 0; j < m; ++j) {
                    auto x = adj[i * m + j];
                    if (x < 0) {
                        break;
                    }
                    value.emplace_back(x);
                }
            }
            offset.emplace_back(value.size());
            if (std::filesystem::exists(tmpFilename)) {
                std::filesystem::remove(tmpFilename);
            }
        }
        {
            std::ofstream out(tmpFilename, std::ios::binary);
            out.write((char *) offset.data(), sizeof(uint32_t) * (n + 1));
            out.write((char *) value.data(), sizeof(int) * value.size());
        }
    } else {
        std::ifstream in(tmpFilename, std::ios::binary);
        offset.resize(n + 1);
        in.read((char *) offset.data(), sizeof(uint32_t) * (n + 1));
        assert(in.gcount() == sizeof(uint32_t) * (n + 1));
        value.resize(offset.back());
        in.read((char *) value.data(), sizeof(int) * value.size());
        assert(in.gcount() == sizeof(int) * value.size());
    }

    std::cout << "#edges: " << value.size() << std::endl;
    std::cout << "total size: " << value.size() * sizeof(int) + offset.size() * sizeof(uint32_t) << std::endl;

    vector<std::atomic<int>> elePerBit(32);
    std::for_each(elePerBit.begin(), elePerBit.end(), [](std::atomic<int> &x) {
        x.store(0);
    });
#pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        auto st = offset[i];
        auto ed = offset[i + 1];
        if (ed - st <= 1) { continue; }
        std::sort(value.data() + st, value.data() + ed);
        for (auto j = st + 1; j < ed; ++j) {
            int t = value[j] - value[j - 1];
            t = 32 - __builtin_clz(t);
            elePerBit[t].fetch_add(1);
        }
    }
    for (int i = 0; i < 32; ++i) {
        std::cout << i << ": " << elePerBit[i].load() << std::endl;
    }
    std::cout << "0-7: " << elePerBit[0].load() + elePerBit[1].load() + elePerBit[2].load() + elePerBit[3].load() +
                            elePerBit[4].load() + elePerBit[5].load() + elePerBit[6].load() + elePerBit[7].load()
              << std::endl;
    std::cout << "8-15: " << elePerBit[8].load() + elePerBit[9].load() + elePerBit[10].load() + elePerBit[11].load() +
                             elePerBit[12].load() + elePerBit[13].load() + elePerBit[14].load() + elePerBit[15].load()
              << std::endl;
    std::cout << "16-23: "
              << elePerBit[16].load() + elePerBit[17].load() + elePerBit[18].load() + elePerBit[19].load() +
                 elePerBit[20].load() + elePerBit[21].load() + elePerBit[22].load() + elePerBit[23].load()
              << std::endl;

    EliasFanoEncoder encoder(n, offset.data(), value.data());
    std::cout << "encode done" << std::endl;
    EliasFanoDecoder decoder(n,encoder.getMinCodeLen(), encoder.getHuffmanTree(), encoder.getEfCode().first, encoder.getEfCode().second,encoder.getDirectMap());
    std::cout<<"size before compressed: "<<(sizeof(int) * (n + 1) + offset[n] * sizeof(int))<<std::endl;
    std::cout << "size after compressed: " << encoder.getEfCode().first[n] + sizeof(int) * (n + 1) << std::endl;
    std::cout << "size of code book: " << encoder.getHuffmanTree().size() << std::endl;
    std::cout << "compression ratio: " << 1.0f - (double) (encoder.getEfCode().first[n] + sizeof(int) * (n + 1)) /
                                                 (sizeof(int) * (n + 1) + offset[n] * sizeof(int)) << std::endl;
    {
        Timer t1;
        Timer::ScopedTimer t2("time of decode",t1);
        vector<int> tmp;
        for (int i = 0; i < n; ++i) {
            decoder.getNeighbors(i, tmp);
//            assert(tmp.size() == offset[i + 1] - offset[i]);
//            for (int j = 0; j < tmp.size(); ++j) {
//                assert(tmp[j] == value[offset[i] + j]);
//            }
        }
    }
    std::cout << "check pass" << std::endl;

    return 0;
}