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


set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -mfma -mavx2")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mfma -mavx2")

#set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -mavx512f -mfma")
#set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx512f -mfma")

set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -Xcompiler -mno-amx-tile -Xcompiler -mno-amx-int8 -Xcompiler -mno-amx-bf16")

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")
set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -O3")
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
    # 编译时启用LTO
    add_compile_options($<$<NOT:$<COMPILE_LANGUAGE:CUDA>>:-flto=8>)  # 排除CUDA文件
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -flto=8")
endif()

set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} --ptxas-options=-v")

# set(CMAKE_CUDA_FLAGS_RELWITHDEBINFO "-lineinfo -O2")
#set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -O2")
set(CMAKE_NVCC_FLAGS_DEBUG "${CMAKE_NVCC_FLAGS_DEBUG} -lineinfo -g -O2")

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
add_compile_options("-mfma")

#find_package(Eigen3 REQUIRED)
#include_directories(${EIGEN3_INCLUDE_DIR})
#link_libraries(Eigen3::Eigen)

find_package(OpenMP 4.5 REQUIRED)
if (OpenMP_CXX_FOUND)
    link_libraries(OpenMP::OpenMP_CXX)
else ()
    message(FATAL_ERROR "omp not found")
endif ()

if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options("-fopenmp")  # 关键编译标志
    #    add_compile_options("-march=native" "-O3")
    #    add_compile_options("-fopt-info-vec")
    #    add_compile_options("-fopt-info-vec-missed")
elseif (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    message(FATAL_ERROR " only support linux ")
else ()
    message(FATAL_ERROR " only support linux ")
endif ()

find_library(IO_URING_LIBRARY NAMES uring)
if (IO_URING_LIBRARY)
    message(STATUS "Found io_uring library: ${IO_URING_LIBRARY}")
    link_libraries(${IO_URING_LIBRARY})
else ()
    message(FATAL_ERROR "io_uring not found")
endif ()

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
set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -G")  # -G 包含设备调试信息（含assert）

include_directories(include)
file(GLOB_RECURSE CUDA_HEADERS
        LIST_DIRECTORIES false
        "include/*.cuh"
        "include/*.cuhh"  # 如果有其他变体扩展名也可添加
)

# 标记这些文件为CUDA语言
if (CUDA_HEADERS)
    set_source_files_properties(${CUDA_HEADERS}
            PROPERTIES
            LANGUAGE CUDA
    )

    # 打印找到的文件列表(调试用)
    message(STATUS "Found CUDA headers:")
    foreach (header ${CUDA_HEADERS})
        message(STATUS "  ${header}")
    endforeach ()
else ()
    message(WARNING "No CUDA header files (*.cuh) found in include directory")
endif ()

set(ENV{OMP_NUM_THREADS} "32")
set(ENV{OMP_PROC_BIND} "spread")

set(SOURCE_FILES "" CACHE STRING INTERNAL)

add_subdirectory(third_party/hnswlib)
link_libraries(hnswlib)

add_subdirectory(src)
enable_testing()
add_subdirectory(testing)
