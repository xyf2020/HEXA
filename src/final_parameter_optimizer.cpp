//
// Created by xuyifei on 25-12-30.
//
#include<omp.h>
#include "final_configs.h"
#include "parallel.hpp"
#include "final.h"
#include"evaluator.h"

namespace final_ns {
    template<typename vec_t, typename res_t, DistanceType distanceType>
    void ParameterOptimizer<vec_t, res_t, distanceType>::findParameter(
            unsigned int K, const vector<float> &targetRecalls, const SearchSpace &searchSpace,
            vector<std::tuple<float, unsigned int, unsigned int, unsigned int>> ans) {
        if (K > Kmax) {
            std::cerr << "K>Kmax: " << K << " " << Kmax << std::endl;
            return;
        }
        std::cout<<"starting working for K: "<<K<<std::endl;
        unsigned nr = targetRecalls.size();
        auto evalFunc = [&](unsigned efSearch, unsigned lookGraph, unsigned reachLimit) {
            unsigned plook = lookGraph * 4;
            vector<std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>>> res_list(
                    nq);
            for (auto &x: res_list) { PRIORITY_QUEUE_RESERVE(x, K + 1); }
            Timer timer;
            timer.start();
#ifdef PAR_THREADS
            parallel_ns::parallel_for(0,nq,[&](int iq){
                __builtin_prefetch(query + iq * dim, 0, 3);
                this->postlistGraphSearch(query + iq * dim, K, lookGraph, plook, efSearch, res_list[iq],reachLimit);
            });
#else
#pragma omp parallel for num_threads(omp_get_num_procs()) proc_bind(spread)
            for (int iq = 0; iq < (int) nq; ++iq) {
                __builtin_prefetch(query + iq * dim, 0, 3);
                this->postlistGraphSearch(query + iq * dim, K, lookGraph, plook, efSearch, res_list[iq],reachLimit);
            }
#endif
            timer.stop();
            vector<vector<int>> ans(nq);
//#pragma omp parallel for num_threads(omp_get_num_procs()) proc_bind(spread)
            for (int iq = 0; iq < (int) nq; ++iq) {
                ans[iq].reserve(K);
                PRIORITY_QUEUE_TRAVERSE_AND_DELETE(res_list[iq], e, {
                    ans[iq].emplace_back(e.second);
                });
            }
            std::cout << "    efSearch: " << efSearch << ", lookGraph: " << lookGraph << ", reachLimit: " << reachLimit
                      << ", ";
            auto rec = evaluator->evaluate(K, ans, omp_get_max_threads(), nullptr, false);
            auto time = timer.elapsed_seconds();
            return std::make_pair(rec, time);
        };
        auto evalStateFunc = [&](State &state) {
            auto tmp = evalFunc(searchSpace.efSearchList[state.efSearchIdx],
                                searchSpace.lookGraphList[state.lookGraphIdx],
                                searchSpace.reachLimitList[state.reachLimitIdx]);
            state.recall = tmp.first;
            state.time = tmp.second;
        };
        constexpr std::array<std::array<int, 3>, 3> directions = {{
                                                                          {0, 0, 1},
                                                                          {0, 1, 0},
                                                                          {1, 0, 0}
                                                                  }};

        State startState(0u, 0u, 0u);
        evalStateFunc(startState); // warm up
        evalStateFunc(startState);
        for (unsigned ri = 0; ri < nr; ri++) {
            float targetRecall = targetRecalls[ri];
            auto curState = startState;
            std::array<unsigned,3> lastUpdate = {0,0,0};
            for (unsigned it = 1; it <= 50 && curState.recall < targetRecall; ++it) {
                std::vector<State> nextStates;
                for (auto dir: directions) {
                    State nextState({
                                            curState.efSearchIdx + dir[0],
                                            curState.lookGraphIdx + dir[1],
                                            curState.reachLimitIdx + dir[2]
                                    });
                    if (!nextState.isValid(searchSpace)) { continue; }
                    evalStateFunc(nextState);
                    if (nextState.recall > curState.recall + 1e-6) { nextStates.emplace_back(std::move(nextState)); }
                }
                if (nextStates.empty()) { break; }
                if (nextStates.size() == 1) {
                    curState = nextStates.front();
                    continue;
                }
                State minGradState;
                float minGrad = std::numeric_limits<float>::max();
                for (auto &s: nextStates) {
                    float grad = (s.time - curState.time) / (s.recall - curState.recall + 1e-6);
                    if (grad < minGrad) {
                        minGrad = grad;
                        minGradState = s;
                    }
                }
                if(minGradState.efSearchIdx!=curState.efSearchIdx){
                    lastUpdate[0] = it;
                }
                if(minGradState.lookGraphIdx!=curState.lookGraphIdx){
                    lastUpdate[1] = it;
                }
                if(minGradState.reachLimitIdx!=curState.reachLimitIdx){
                    lastUpdate[2] = it;
                }
                State nextState=curState;
                bool flag=false;
                if(lastUpdate[0]+6<it){
                    flag=true;
                    nextState.efSearchIdx = curState.efSearchIdx + 2;
                }
                if(lastUpdate[1]+6<it){
                    flag=true;
                    nextState.lookGraphIdx = curState.lookGraphIdx + 2;
                }
                if(lastUpdate[2]+6<it){
                    flag=true;
                    nextState.reachLimitIdx = curState.reachLimitIdx + 2;
                }
                if(flag && nextState.isValid(searchSpace)){
                    evalStateFunc(nextState);
                    if (nextState.recall > curState.recall + 1e-6) {
                        float grad = (nextState.time - curState.time) / (nextState.recall - curState.recall + 1e-6);
                        if(grad<minGrad){
                            minGrad=grad;
                            minGradState=nextState;
                        }
                    }
                }
                if(minGradState.efSearchIdx!=curState.efSearchIdx){
                    lastUpdate[0] = it;
                }
                if(minGradState.lookGraphIdx!=curState.lookGraphIdx){
                    lastUpdate[1] = it;
                }
                if(minGradState.reachLimitIdx!=curState.reachLimitIdx){
                    lastUpdate[2] = it;
                }
                curState = minGradState;
                // std::cout<<"  cur: "<<", efSearch: "<<searchSpace.efSearchList[curState.efSearchIdx]<<", lookGraph: "<<searchSpace.lookGraphList[curState.lookGraphIdx]<<", reachLimit: "<<searchSpace.reachLimitList[curState.reachLimitIdx]<<", recall: "<<curState.recall<<std::endl;
                std::cout << std::endl;
            }
            std::cout << "target recall: " << targetRecall << " cur recall: " << curState.recall << "cur time: "
                      << curState.time << ", cur QPS: " << nq / curState.time << ", efSearch: "
                      << searchSpace.efSearchList[curState.efSearchIdx] << ", lookGraph: "
                      << searchSpace.lookGraphList[curState.lookGraphIdx] << ", reachLimit: "
                      << searchSpace.reachLimitList[curState.reachLimitIdx] << std::endl;
            if(ans.empty() || std::get<0>(ans.back()) < curState.recall){
                ans.emplace_back(curState.recall, searchSpace.efSearchList[curState.efSearchIdx],
                                 searchSpace.lookGraphList[curState.lookGraphIdx],
                                 searchSpace.reachLimitList[curState.reachLimitIdx]);
            }
            startState = curState;
        }
        if(ans.size()>0){
            records.emplace_back(K,ans);
        }
    }

    template<typename vec_t, typename res_t, DistanceType distanceType>
    void ParameterOptimizer<vec_t, res_t, distanceType>::save(const std::string &paramFilename) {
        // 根据 K 去重：若 records 中已有相同 K，则合并 ans；否则直接插入
        std::unordered_map<unsigned, std::vector<std::tuple<float, unsigned, unsigned, unsigned>>> mapK;
        for (const auto& r : records) {
            unsigned k = r.first;
            const auto& vec = r.second;
            auto& target = mapK[k];
            target.insert(target.end(), vec.begin(), vec.end());
        }
        records.clear();
        for (auto& [k, vec] : mapK) {
            // 对 vec 按 recall 降序去重（保留 recall 最大的唯一项）
            std::sort(vec.begin(), vec.end(),
                      [](const auto& a, const auto& b) {
                          return std::get<0>(a) > std::get<0>(b);
                      });
            auto last = std::unique(vec.begin(), vec.end(),
                                    [](const auto& a, const auto& b) {
                                        return std::get<0>(a) == std::get<0>(b);
                                    });
            vec.erase(last, vec.end());
            // 按 recall（第一个元素）升序排列
            std::sort(vec.begin(), vec.end(),
                      [](const auto& a, const auto& b) {
                          return std::get<0>(a) < std::get<0>(b);
                      });
            records.emplace_back(k, std::move(vec));
        }
        // 按 K（pair 的 first）升序排列
        std::sort(records.begin(), records.end(),
                  [](const auto& a, const auto& b) {
                      return a.first < b.first;
                  });
        std::ofstream out(paramFilename, std::ios::binary);
        if(!out){
            std::cerr<<"Cannot open file "<<paramFilename<<" for writing"<<std::endl;
            return;
        }
        unsigned nRecords = records.size();
        out.write((char*)&nRecords, sizeof(nRecords));
        for(const auto& r : records){
            unsigned k = r.first;
            out.write((char*)&k, sizeof(k));
            const auto& vec = r.second;
            unsigned nVec = vec.size();
            out.write((char*)&nVec, sizeof(nVec));
            for(const auto& t : vec){
                float recall = std::get<0>(t);
                unsigned efSearch = std::get<1>(t);
                unsigned lookGraph = std::get<2>(t);
                unsigned reachLimit = std::get<3>(t);
                out.write((char*)&recall, sizeof(recall));
                out.write((char*)&efSearch, sizeof(efSearch));
                out.write((char*)&lookGraph, sizeof(lookGraph));
                out.write((char*)&reachLimit, sizeof(reachLimit));
            }
        }
        out.close();
    }

#define VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC(name, vec_t, res_t, distType) \
    template class ParameterOptimizer<vec_t,res_t,distType>;

#include "definition_list.h"

#undef VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC

}