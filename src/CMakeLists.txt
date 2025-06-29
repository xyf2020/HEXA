
file(GLOB_RECURSE SRC "${CMAKE_CURRENT_SOURCE_DIR}/*.cu" "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/*.c")
list(FILTER SRC EXCLUDE REGEX "main_.*\\.[cpp|cu|c]")
message("src files: ${SRC}")
set(SOURCE_FILES "${SRC}" CACHE STRING INTERNAL FORCE)

add_executable(hello_world main_helloworld.cu ${SOURCE_FILES})

add_executable(build_index main_build_index.cu ${SOURCE_FILES})

add_custom_target(
        build_index_sift1m
        COMMAND build_index /home/xuyifei/projects/bi_index/inis/sift1m.ini
        DEPENDS build_index
)