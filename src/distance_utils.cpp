//
// Created by xuyifei on 25-5-13.
//
#include <cassert>
#include "common_utils.h"
#include "distance_utils.h"

DistanceType getDistanceType(const std::string &str){
    std::string s(str);
    biindex::stringToLower(s);
    using enum DistanceType;
    if(s=="cosine"){
        return cosine;
    }else if(s=="l2"){
        return l2;
    }else{
        assert(false);
    }
}