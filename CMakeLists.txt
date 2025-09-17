cmake_minimum_required(VERSION 3.28)
project(bi_index)

#find_package(CUDA REQUIRED)
set(CMAKE_CUDA_COMPILER /usr/local/cuda-12.6/bin/nvcc)
enable_language(CUDA)
set(CMAKE_CUDA_ARCHITECTURES "75")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -arch=sm_75")
message(STATUS "NVCC路径: ${CUDA_NVCC_EXECUTABLE}")

set(CMAKE_EXPORT_BUILDSYSTEM_TARGETS ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --extended-lambda")
add_compile_options(-msse3)
add_compile_options(-mbmi -mbmi2)
add_compile_options(-mavx512f)


#set(CMAKE_CUDA_FLAGS_DEBUG "-G -lineinfo --ptxas-options=-v")
set(CMAKE_CUDA_FLAGS_DEBUG "--ptxas-options=-v")
set(CMAKE_CUDA_FLAGS_RELWITHDEBINFO "-lineinfo -O2")
set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-g -O2")

link_libraries(numa)

find_package(GSL REQUIRED)
message(STATUS "Found GSL: ${GSL_VERSION}")
message(STATUS "GSL include directory: ${GSL_INCLUDE_DIR}")
message(STATUS "GSL libraries: ${GSL_LIBRARIES}")
include_directories(${GSL_INCLUDE_DIRS})
link_libraries(
        GSL::gsl
        GSL::gslcblas
)

include_directories(${CUDA_INCLUDE_DIRS})
include_directories(${CUDAToolkit_INCLUDE_DIRS})

find_library(CUTENSOR_LIB cutensor)
message(STATUS "Found cutensor library: ${CUTENSOR_LIB}")
link_libraries(${CUTENSOR_LIB})

add_compile_options("-msse4.1")

#find_package(Eigen3 REQUIRED)
#include_directories(${EIGEN3_INCLUDE_DIR})
#link_libraries(Eigen3::Eigen)

find_package(OpenMP 4.5 REQUIRED)
if(OpenMP_CXX_FOUND)
    link_libraries(OpenMP::OpenMP_CXX)
else ()
    message(FATAL_ERROR "omp not found")
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options("-fopenmp")  # 关键编译标志
#    add_compile_options("-march=native" "-O3")
#    add_compile_options("-fopt-info-vec")
    #    add_compile_options("-fopt-info-vec-missed")
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    message(FATAL_ERROR " only support linux ")
else()
    message(FATAL_ERROR " only support linux ")
endif()

find_library(IO_URING_LIBRARY NAMES uring)
if (IO_URING_LIBRARY)
    message(STATUS "Found io_uring library: ${IO_URING_LIBRARY}")
    link_libraries(${IO_URING_LIBRARY})
else ()
    message(FATAL_ERROR "io_uring not found")
endif()

set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")

find_package(Boost REQUIRED COMPONENTS program_options)
link_libraries(
        Boost::program_options
)


find_package(CUDAToolkit REQUIRED)
# 让所有 CUDA 目标自动链接 cuBLAS
#list(APPEND CMAKE_CUDA_STANDARD_LIBRARIES "cublas")
link_libraries(CUDA::cublas)

find_package(Python COMPONENTS Interpreter Development REQUIRED)
message("Python include directories: ${Python_INCLUDE_DIRS}")
message("Python libraries: ${Python_LIBRARIES}")
execute_process(
        COMMAND ${Python_EXECUTABLE} -c "import numpy; print(numpy.get_include())"
        OUTPUT_VARIABLE NUMPY_INCLUDE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
)
message("NumPy include directory: ${NUMPY_INCLUDE_DIR}")

set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS} --extended-lambda)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -G")  # -G 包含设备调试信息（含assert）

include_directories(include)
file(GLOB_RECURSE CUDA_HEADERS
        LIST_DIRECTORIES false
        "include/*.cuh"
        "include/*.cuhh"  # 如果有其他变体扩展名也可添加
)

# 标记这些文件为CUDA语言
if(CUDA_HEADERS)
    set_source_files_properties(${CUDA_HEADERS}
            PROPERTIES
            LANGUAGE CUDA
    )

    # 打印找到的文件列表(调试用)
    message(STATUS "Found CUDA headers:")
    foreach(header ${CUDA_HEADERS})
        message(STATUS "  ${header}")
    endforeach()
else()
    message(WARNING "No CUDA header files (*.cuh) found in include directory")
endif()

set(ENV{OMP_NUM_THREADS} "32")
set(ENV{OMP_PROC_BIND} "spread")

set(SOURCE_FILES "" CACHE STRING INTERNAL)

add_subdirectory(third_party/hnswlib)
link_libraries(hnswlib)

add_subdirectory(src)
enable_testing()
add_subdirectory(testing)

# 只对cu文件link cublas curand
#get_property(all_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
#message(STATUS "ALL TARGETS: ${all_targets}")
#foreach(target IN LISTS all_targets)
#    # 检查目标是否是可执行文件
#    get_target_property(target_type ${target} TYPE)
#    if(NOT target_type STREQUAL "EXECUTABLE")
#        continue()
#    endif()
#
#    # 获取目标的源文件列表
#    get_target_property(source_files ${target} SOURCES)
#
#    # 检查是否有.cu文件
#    set(has_cu_files FALSE)
#    foreach(source_file IN LISTS source_files)
#        if(source_file MATCHES "\\.cu$")
#            set(has_cu_files TRUE)
#            break()
#        endif()
#    endforeach()
#
#    # 如果有.cu文件，链接cublas和curand
#    if(has_cu_files)
#        message(STATUS "Target ${target} contains CUDA files, linking cublas and curand")
#        target_link_libraries(${target} PRIVATE
#                CUDA::cublas
#                CUDA::curand)
#    endif()
#endforeach()