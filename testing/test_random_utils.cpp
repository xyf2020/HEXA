//
// Created by xuyifei on 25-7-27.
//
#include <cassert>
#include "random_utils.h"
int main(){
    const float delta=1e-6;
    int dim=128;
    auto p=std::move(RandomUtils::generateRandomOrthogonalMatrix(128));
    assert(p.size()==dim);
    for(int i=0;i<dim;i++){
        assert(p[i].size()==dim);
    }
    for(int i=0;i<dim;++i){
        for(int j=0;j<dim;++j){
            float sum=0;
            for(int k=0;k<dim;++k){
                sum+=p[i][k]*p[j][k];
            }
            if(i==j){
                assert(std::abs(1-sum)<delta);
            }else{
                assert(std::abs(sum)<delta);
            }
        }
    }
    return 0;
}