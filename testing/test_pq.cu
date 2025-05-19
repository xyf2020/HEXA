//
// Created by xuyifei on 25-5-13.
//
#include <boost/program_options.hpp>
#include <iostream>
#include "file_vector_reader.h"
#include "build_pq.cuh"
#include "common_utils.h"
#include "scan_pq_gpu.cuh"

namespace po = boost::program_options;
using std::string;

template<typename vec_t, typename res_t>
void testBuild(int bytePerVec, const string &baseFilename, const string &prefix){
    FileVectorReader<vec_t> reader(baseFilename.c_str());
    BuildPQ<vec_t> buildPQ(bytePerVec,1024,20,4,reader);
    std::cout<<"build pq done"<<std::endl;
    string pivotFilename=prefix+"_pivots.bin";
    string codeFilename=prefix+"_pq_codes.bin";
    buildPQ.saveCodebook(pivotFilename);
    std::cout<<"save pivots done"<<std::endl;
    buildPQ.encodeVectors(codeFilename);
    std::cout<<"save distance done"<<std::endl;
}

void testEncode(const string &prefix){
    string pivotFilename=prefix+"_pivots.bin";
    GpuPivots<float> gpuPivots(pivotFilename,0);
    int n=2025;
    std:vector<uint8_t> gt(gpuPivots.getBytePerVec() * n);
    std::iota(gt.begin(),gt.end(),0);
//    RandomUtils::fullArr<uint8_t>(0,255,gt.data(),gt.size());
    std::vector<float> data(gpuPivots.getDim()*n); // (nq, bpv, subDim)
    auto p=gpuPivots.getHstPivots();
    auto dim=gpuPivots.getDim(),subDim=gpuPivots.getSubDim();
    auto bpv=gpuPivots.getBytePerVec();
    for(size_t i=0;i<n;++i){
        for(size_t j=0;j<bpv;++j){
            memcpy(data.data() + i*dim + j*subDim,p+256*subDim *j + subDim * gt[i*bpv+j],subDim*sizeof(float));
        }
    }
    float *devData;
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devData,data.size()*sizeof(float)));
    CHECK_CUDA_RETURN_CODE(cudaMemcpy(devData,data.data(),data.size()*sizeof(float),cudaMemcpyHostToDevice));
    uint8_t *devCodesCol,*devCodesRow;
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCodesCol,n*bpv*sizeof(uint8_t)));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCodesRow,n*bpv*sizeof(uint8_t)));
    gpuPivots.encode(n,devData,devCodesCol,0);
    //devCodes (bytePerVec,n)
    std::vector<uint8_t> ans(n*bpv);
    if(n>1){
        cublasLtHandle_t handle;
        CHECK_CUBLAS_STATUS(cublasLtCreate(&handle));
//        devTranspose<uint8_t>(bpv, n, devCodesCol, devCodesRow, handle, 0);
        devPermutation<uint8_t,uint8_t,2>(std::array<int64_t,2>({bpv,n}),std::array<int,2>({1,0}),devCodesCol,devCodesRow,0);
        CHECK_CUDA_RETURN_CODE(cudaMemcpy(ans.data(), devCodesRow, n * bpv * sizeof(uint8_t), cudaMemcpyDeviceToHost));
        CHECK_CUBLAS_STATUS(cublasLtDestroy(handle));
    }else{
        CHECK_CUDA_RETURN_CODE(cudaMemcpy(ans.data(), devCodesCol, n * bpv * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    }
    for(size_t i=0;i<ans.size();++i){
        assert(ans[i]==gt[i]);
    }

    CUDA_FREE_ALL(devData,devCodesCol,devCodesRow);
}

int main(int argc, char *argv[]) {
    string baseFilename, queryFilename, vecType, indexPrefix;
    int bytePerVec;
    DistanceType distType;
    try {
        po::options_description desc("Required options");
        desc.add_options()
                ("help,h", "显示帮助信息")
                ("base,b", po::value<std::string>()->required(), "base vector filename")
                ("query,q", po::value<std::string>()->required(), "query file name")
                ("base_vector_type", po::value<std::string>(), "data type of vector, (int8, uint8, float)")
                ("distType,d", po::value<std::string>(), "l2, cosine")
                ("byte_per_vec", po::value<int>(), "byte per vector")
                ("index_prefix", po::value<string>(), "index prefix");
        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help")) {
            std::cout << desc << "\n";
            return 1;
        }
        po::notify(vm);
        vecType = vm["base_vector_type"].as<string>();
        distType=getDistanceType(vm["distType"].as<string>());
        bytePerVec = vm["byte_per_vec"].as<int>();
        baseFilename = vm["base"].as<string>();
        queryFilename = vm["query"].as<string>();
        indexPrefix = vm["index_prefix"].as<string>();
        biindex::stringToLower(vecType);
        biindex::checkPathPrefix(indexPrefix);
    } catch (std::exception &e) {
        std::cerr << "Error" << e.what() << std::endl;
        return 1;
    }

#define VECTOR_TYPE_RES_TYPE_FUNC(name,vec_t, res_t) \
    if(vecType==name){                               \
        testBuild<vec_t,res_t>(bytePerVec,baseFilename,indexPrefix); \
    }else
//    if(vecType==name){                               \
//        testBuild<vec_t,res_t>(bytePerVec,baseFilename,indexPrefix); \
//        testEncode(indexPrefix);\
//    }else
#include "definition_list.h"
#undef  VECTOR_TYPE_RES_TYPE_FUNC
    {
        std::cerr<<"Error! wrong parameter base_vector_type"<<std::endl;
    }
    return 0;
}