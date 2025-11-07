
file(GLOB_RECURSE SRC "${CMAKE_CURRENT_SOURCE_DIR}/*.cu" "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/*.c")
list(FILTER SRC EXCLUDE REGEX "main_.*\\.[cpp|cu|c]")
message("src files: ${SRC}")
set(SOURCE_FILES "${SRC}" CACHE STRING INTERNAL FORCE)

add_executable(hello_world main_helloworld.cu ${SOURCE_FILES})

add_executable(build_index main_build_index.cu ${SOURCE_FILES})

#add_custom_target(
#        build_index_sift1m
#        COMMAND build_index --config /home/xuyifei/projects/bi_index/inis/sift1m.ini --clear_middle_result false
#        DEPENDS build_index
#)

set(PARAM_SETS
    "build_index_sift1m::--config /home/xuyifei/projects/bi_index/inis/sift1m.ini --clear_middle_result false --reuse true"
    "build_index_sift10m::--config /home/xuyifei/projects/bi_index/inis/sift10m.ini --clear_middle_result false --reuse true"
        "build_index_sift100m::--config /home/xuyifei/projects/bi_index/inis/sift100m.ini --clear_middle_result false --reuse true"
)
# 为每组参数生成脚本
foreach(param_set ${PARAM_SETS})
    # 解析参数组名称和参数
    string(REPLACE "::" ";" parts ${param_set})
    list(GET parts 0 param_set_name)
    list(GET parts 1 parameters)

    get_target_property(OUT_DIR build_index RUNTIME_OUTPUT_DIRECTORY)
    if(NOT OUT_DIR)
        set(OUT_DIR ${CMAKE_CURRENT_BINARY_DIR})
    endif()

    # 获取可执行文件名
    get_target_property(EXE_NAME build_index OUTPUT_NAME)
    if(NOT EXE_NAME)
        set(EXE_NAME build_index)
    endif()

    # 组合完整路径
    if(CMAKE_HOST_WIN32)
        set(TARGET_NAME "${OUT_DIR}/${EXE_NAME}.exe")
    else()
        set(TARGET_NAME "${OUT_DIR}/${EXE_NAME}")
    endif()
    set(PARAM_SET_NAME ${param_set_name})
    set(PARAMETERS ${parameters})
    set(LOG_DIR "${PROJECT_SOURCE_DIR}/log")
    if(NOT EXISTS "${LOG_DIR}")
        file(MAKE_DIRECTORY "${LOG_DIR}")
        message(STATUS "创建目录: ${LOG_DIR}")
    endif()
    # 配置生成脚本
#    configure_file(
#            ${PROJECT_SOURCE_DIR}/inis/launch_template.sh.in
#            ${PROJECT_SOURCE_DIR}/launches/launch_${param_set_name}.sh
#            @ONLY
#    )
endforeach()


add_executable(search main_search.cpp ${SOURCE_FILES})
#target_compile_options(search PRIVATE -fsanitize=address -fno-omit-frame-pointer)
#target_link_options(search PRIVATE -fsanitize=address)

set(PARAM_SETS
        "search_sift1m::--config /home/xuyifei/projects/bi_index/inis/sift1m.ini"
        "search_sift10m::--config /home/xuyifei/projects/bi_index/inis/sift10m.ini"
        "search_sift100m::--config /home/xuyifei/projects/bi_index/inis/sift100m.ini"
)
foreach(param_set ${PARAM_SETS})
    # 解析参数组名称和参数
    string(REPLACE "::" ";" parts ${param_set})
    list(GET parts 0 param_set_name)
    list(GET parts 1 parameters)

    get_target_property(OUT_DIR search RUNTIME_OUTPUT_DIRECTORY)
    if(NOT OUT_DIR)
        set(OUT_DIR ${CMAKE_CURRENT_BINARY_DIR})
    endif()

    # 获取可执行文件名
    get_target_property(EXE_NAME search OUTPUT_NAME)
    if(NOT EXE_NAME)
        set(EXE_NAME search)
    endif()

    # 组合完整路径
    if(CMAKE_HOST_WIN32)
        set(TARGET_NAME "${OUT_DIR}/${EXE_NAME}.exe")
    else()
        set(TARGET_NAME "${OUT_DIR}/${EXE_NAME}")
    endif()
    set(PARAM_SET_NAME ${param_set_name})
    set(PARAMETERS ${parameters})
    set(LOG_DIR "${PROJECT_SOURCE_DIR}/log")
    if(NOT EXISTS "${LOG_DIR}")
        file(MAKE_DIRECTORY "${LOG_DIR}")
        message(STATUS "创建目录: ${LOG_DIR}")
    endif()
    # 配置生成脚本
    configure_file(
            ${PROJECT_SOURCE_DIR}/inis/launch_template.sh.in
            ${PROJECT_SOURCE_DIR}/launches/launch_${param_set_name}.sh
            @ONLY
    )
endforeach()

add_executable(final_build main_final_build.cu ${SOURCE_FILES})
add_executable(final_analysis main_final_analysis.cu ${SOURCE_FILES})
target_link_libraries(final_analysis PRIVATE Python::Python)
target_include_directories(final_analysis PRIVATE ${Python_INCLUDE_DIRS} ${NUMPY_INCLUDE_DIR})
