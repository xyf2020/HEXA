//
// Created by xuyifei on 25-7-16.
//
#include "reusable_thread.h"

uint32_t ReusableThread::nCPU = 0;
std::once_flag ReusableThread::initFlag;