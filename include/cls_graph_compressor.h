//
// Created by xuyifei on 25-6-23.
//

#ifndef BI_INDEX_CLS_GRAPH_COMPRESSOR_H
#define BI_INDEX_CLS_GRAPH_COMPRESSOR_H

#include <vector>
#include <fstream>
#include "reader.h"
#include "elias_fano_compressor.h"

using reader_ns::ClsGraphReader, std::ofstream, std::vector;

class ClsGraphCompressor : ClsGraphReader {
public:
    ClsGraphCompressor(const string &graphFilename) : ClsGraphReader(graphFilename, -1) {

    }

    void save(const string &cpGraphFilename) {
        ofstream out(cpGraphFilename, std::ios::binary);
        auto write = [&out](const auto &x) {
            out.write((const char *) &x, sizeof(x));
        };
        write(nCls);
        out.write((const char *) clsSize.data(), nCls * sizeof(int));
        auto p1 = out.tellp();
        vector<size_t> graphPos;
        graphPos.emplace_back(
                NUM_ITER(((size_t) out.tellp() + nCls * sizeof(size_t)), SSD_BLOCK_SIZE) * SSD_BLOCK_SIZE);
        for (int c = 0; c < nCls; ++c) {
            auto _g = getGraph(c);
            const auto &csrOffset=_g.first;
            const auto &csrValues=_g.second;
#pragma omp parallel for
            for (int i = 0; i < clsSize[c]; ++i) {
                assert(csrOffset[i] < csrOffset[i + 1]);
                std::sort(csrValues + csrOffset[i], csrValues + csrOffset[i + 1]);
            }
            EliasFanoEncoder encoder(clsSize[c], csrOffset, csrValues);
            out.seekp(graphPos.back(), out.beg);
            write((uint32_t) encoder.getMinCodeLen());
            write((uint32_t) encoder.getHuffmanTree().size());
            out.write((const char *) encoder.getHuffmanTree().data(),
                      encoder.getHuffmanTree().size() * sizeof(HuffmanNode));
            write((uint32_t) encoder.getDirectMap().size());
            out.write((const char *) encoder.getDirectMap().data(),
                      encoder.getDirectMap().size() * sizeof(DirectMapHuffmanNode));
            auto [efOffsets, efValues] = encoder.getEfCode();
            out.write((const char *) efOffsets, (clsSize[c] + 1) * sizeof(int));
            uint32_t efValuesSize = efOffsets[clsSize[c]];
            size_t t = (size_t) out.tellp() + sizeof(size_t);
            t = NUM_ITER(t, SSD_BLOCK_SIZE) * SSD_BLOCK_SIZE;
            write(t);
            out.seekp(t, out.beg);
            out.write((const char *) efValues, efValuesSize);
            graphPos.emplace_back(NUM_ITER((size_t) out.tellp(), SSD_BLOCK_SIZE) * SSD_BLOCK_SIZE);
            releaseGraph(c);
        }
        graphPos.pop_back();
        out.seekp(p1, out.beg);
        out.write((const char *) graphPos.data(), graphPos.size() * sizeof(size_t));
    }

protected:
    using ClsGraphReader::nCls;
};

#endif //BI_INDEX_CLS_GRAPH_COMPRESSOR_H
