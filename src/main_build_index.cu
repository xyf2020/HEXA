//
// Created by xuyifei on 25-5-9.
//
#include <cassert>
#include <string>
#include <iostream>
#include "logger.h"
#include "config.h"

using std::string;

int main(int argc,char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <config_file_path>" << std::endl;
        return 1;
    }
    string configFilename = argv[1];
    auto config=Config::getConfig(configFilename);
    return 0;
}