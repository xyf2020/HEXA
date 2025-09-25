//
// Created by xuyifei on 25-9-24.
//

#ifndef BI_INDEX_FINAL_H
#define BI_INDEX_FINAL_H

#include <iostream>
#include <string>
#include <vector>

namespace final_ns {
    using std::string,std::vector;
    template<typename vec_t>
    class IndexBuilder {
    public:
        IndexBuilder(const string &dataFilename, unsigned nGraph, unsigned elePerPostList, const vector<unsigned > &dev_list);

        ~IndexBuilder(){
            if (topCentroids) {
                free(topCentroids);
                topCentroids = 0;
            }
        }

        void buildPQ(unsigned nSubVec);

        void compressAdj();

        void saveIndex(const string &indexFilename);

    protected:
        vector<unsigned> dev_list;
        const string dataFilename;
        unsigned nGraph;
        unsigned elePerPostList;
        unsigned n;
        unsigned dim;

        float *topCentroids=nullptr;
        vector<vector<int>> node_of_graph;
    };

    class IndexSearcher {
    public:
        IndexSearcher(const string &dataFilename, const string &indexFilename);
    };
}

#endif //BI_INDEX_FINAL_H
