//
// Created by xuyifei on 25-5-9.
//
#include <boost/program_options.hpp>
#include <iostream>
#include <cstring>
#include <vector>
#include <fstream>
#include <algorithm>
#include "file_vector_reader.h"
#include "random_utils.h"

namespace po = boost::program_options;
using std::string;

template<typename T>
void testRead(string filename, uint32_t m) {
    std::cout<<"start testing"<<std::endl;
    const uint32_t blockSize = 32;
    uint32_t dim, n;
    std::vector<T> result;
    std::vector<uint32_t> indices;
    {
        FileVectorReader<T> reader(filename.c_str());
        n = reader.getN();
        dim = reader.getDim();
        assert(n>=m);
        RandomUtils::sampleInteger(indices, n, m);
        assert(indices.size()==m);
        m = std::min(m, n);
        m = std::max(blockSize, m);
        std::vector<uint32_t> blockIndices;
        blockIndices.reserve(blockSize);
        std::vector<T> blockResult(blockSize * dim);
        auto readerCtx = reader.registerThread();
        for (uint32_t i = 0; i < m; i += blockSize) {
            uint32_t bs = std::min(m - i, blockSize);
            blockIndices.assign(indices.data() + i, indices.data() + i + bs);
            reader.readVectors(readerCtx, blockIndices, blockResult.data());
            for (size_t j = 0; j < bs; ++j) {
                result.emplace_back(blockResult[j * dim]);
            }
        }
        reader.deregisterThread();
        std::cout << "read done!" << std::endl;
    }
    std::cout << "start check correctness" << std::endl;
    {
        std::ifstream in(filename, std::ios::binary);
        T truth;
        size_t vecSize = dim * sizeof(T);
        for (uint32_t i = 0; i < indices.size(); ++i) {
            size_t idx = indices[i];
            in.seekg(8 + idx * vecSize, std::ios::beg);
            in.read((char *) &truth, sizeof(T));
            assert(truth == result[i]);
        }
        std::cout << "check done!" << std::endl;
    }

}

int main(int argc, char *argv[]) {
    string filename;
    string vecTypeStr;
    int m;
    try {
        po::options_description desc("Required options");
        desc.add_options()
                ("help,h", "显示帮助信息")
                ("base,b", po::value<std::string>()->required(), "vector filename")
                ("vector_type", po::value<std::string>(), "data type of vector, (int8, uint8, float)")
                ("test_number,m", po::value<uint32_t>(), "number of vector to be read");
        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help")) {
            std::cout << desc << "\n";
            return 1;
        }
        po::notify(vm);
        vecTypeStr = vm["vector_type"].as<string>();
        filename = vm["base"].as<string>();
        m = vm["test_number"].as<uint32_t>();
        std::transform(vecTypeStr.begin(),vecTypeStr.end(),vecTypeStr.begin(),::tolower);
    } catch (std::exception &e) {
        std::cerr << "Error" << e.what() << std::endl;
        return 1;
    }
#define VECTOR_TYPE_FUNC(Name,Type) \
       if(vecTypeStr == Name){                     \
            testRead<Type>(filename, m);                                         \
       }else
#include "definition_list.h"
#undef VECTOR_TYPE_FUNC
    {
        std::cerr<<"Error parameter: vector_type"<<std::endl;
        std::terminate();
    }

    return 0;
}