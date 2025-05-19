//
// Created by xuyifei on 25-5-9.
//
#include <cassert>
#include <cstdint>
#include "random_utils.h"

std::once_flag RandomUtils::init_flag;
thread_local std::mt19937 RandomUtils::generator;

std::uniform_int_distribution<int> RandomUtils::i01_dist(0, 1);
std::uniform_real_distribution<float> RandomUtils::f01_dist(0.0, 1.0);
std::uniform_real_distribution<float> RandomUtils::fn11_dist(-1.0, 1.0);
