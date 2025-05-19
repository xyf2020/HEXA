//
// Created by xuyifei on 25-5-11.
//
#include <cstdint>
#include <fstream>
#include "common_utils.h"

namespace biindex{
    void stringToLower(std::string &str){
        std::transform(str.begin(),str.end(),str.begin(),::tolower);
    }

    void checkPathPrefix(std::string &str){
        if (!str.ends_with('/')) {
            str += '/';
        }
        if(!std::filesystem::exists(str)){
            std::filesystem::create_directory(str);
            std::cout<<"build directory: "<<str<<std::endl;
        }
    }
}