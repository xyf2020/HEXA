cmake_minimum_required(VERSION 3.28)

# 1. 先设置 CUDA 架构
set(CMAKE_CUDA_COMPILER /usr/local/cuda-12.6/bin/nvcc)
set(CMAKE_CUDA_ARCHITECTURES 75)

# 2. 声明项目
project(bi_index LANGUAGES CXX CUDA)

# 3. 基础配置
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_BUILDSYSTEM_TARGETS ON)

# --- 全局关闭警告 ---
add_compile_options(-w)

# --- 全局编译优化 (直接设置全局变量，不要在 target 里重复加) ---
# 【关键】定义一个通用的指令集变量，Release 和 Debug 都用
set(CPU_ARCH_FLAGS "-march=native -msse3 -mssse3 -msse4.1 -mfma -mavx2 -fopenmp")

set(CMAKE_CXX_FLAGS_RELEASE "-O3 ${CPU_ARCH_FLAGS} -finline-functions -finline-limit=100000 -fno-semantic-interposition -DNDEBUG")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --extended-lambda --expt-relaxed-constexpr --use_fast_math -lineinfo")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} ${CPU_ARCH_FLAGS} -Xcompiler=-O3,-msse3,-mssse3,-msse4.1,-mfma,-mavx2,-finline-functions,-finline-limit=100000")

# 【关键修复】Debug 模式也加上 CPU 指令集，否则无法编译 AVX/FMA 代码
set(CMAKE_CXX_FLAGS_DEBUG "-g -O1 ${CPU_ARCH_FLAGS} -w")
set(CMAKE_CUDA_FLAGS_DEBUG "-G -g -O1 ${CPU_ARCH_FLAGS} --ptxas-options=-v")

# ==========================================
# 4. 依赖库处理 (先做这个)
# ==========================================
link_libraries(numa)

find_package(GSL REQUIRED)
link_libraries(GSL::gsl GSL::gslcblas)

find_package(CUDAToolkit REQUIRED)
link_libraries(CUDA::cublas)

find_library(CUTENSOR_LIB cutensor REQUIRED)
link_libraries(${CUTENSOR_LIB})

find_package(OpenMP 4.5 REQUIRED)
link_libraries(OpenMP::OpenMP_CXX)

find_library(IO_URING_LIBRARY NAMES uring REQUIRED)
link_libraries(${IO_URING_LIBRARY})

find_package(Boost REQUIRED COMPONENTS program_options)
link_libraries(Boost::program_options)

find_package(Python COMPONENTS Interpreter Development REQUIRED)
execute_process(
        COMMAND ${Python_EXECUTABLE} -c "import numpy; print(numpy.get_include())"
        OUTPUT_VARIABLE NUMPY_INCLUDE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
)

# ==========================================
# 5. 【关键】先清洗变量，再设置 Include
# ==========================================
function(clean_include_dirs var_name)
    set(cleaned_list "${${var_name}}")
    if(cleaned_list)
        list(REMOVE_ITEM cleaned_list "/usr/include" "/usr/local/include")
        set(${var_name} "${cleaned_list}" PARENT_SCOPE)
    endif()
endfunction()

clean_include_dirs(Python_INCLUDE_DIRS)
clean_include_dirs(NUMPY_INCLUDE_DIR)

# 全局头文件目录 (现在设置，后面的库都能继承)
include_directories(include)
include_directories(${Python_INCLUDE_DIRS} ${NUMPY_INCLUDE_DIR})

# ==========================================
# 6. 【简化】ini 静态库 (不要手动加重复的编译选项)
# ==========================================
add_library(ini_utils STATIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src/INIReader.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/ini.c
)
# 只需要设置头文件路径，编译选项自动继承全局的
target_include_directories(ini_utils PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)
# 全局链接
link_libraries(ini_utils)

# ==========================================
# 7. 项目结构
# ==========================================
add_subdirectory(third_party/hnswlib)
link_libraries(hnswlib)

add_subdirectory(src)
enable_testing()
add_subdirectory(testing)