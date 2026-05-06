
file(GLOB_RECURSE SRC "${CMAKE_CURRENT_SOURCE_DIR}/*.cu" "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/*.c")
#list(FILTER SRC EXCLUDE REGEX "main_.*\\.[cpp|cu|c]")
list(FILTER SRC EXCLUDE REGEX "main_.*\\.(cpp|cu|c)$")
list(FILTER SRC EXCLUDE REGEX "(ini\.c|INIReader\.cpp)$")
message("src files: ${SRC}")
set(SOURCE_FILES "${SRC}" CACHE STRING INTERNAL FORCE)

add_executable(hello_world main_helloworld.cu ${SOURCE_FILES})

add_executable(build_index main_build_index.cu ${SOURCE_FILES})

add_executable(search main_search.cpp ${SOURCE_FILES})

add_executable(final_build main_final_build.cu ${SOURCE_FILES})

#target_compile_options(final_build PRIVATE
#        $<$<COMPILE_LANGUAGE:CUDA>:--device-lto>
#)

add_executable(final_search main_final_search.cpp ${SOURCE_FILES})
add_executable(final_analysis main_final_analysis.cu ${SOURCE_FILES})
target_link_libraries(final_analysis PRIVATE Python::Python)
target_include_directories(final_analysis PRIVATE ${Python_INCLUDE_DIRS} ${NUMPY_INCLUDE_DIR})
add_executable(make_gt main_make_gt.cu ${SOURCE_FILES})

add_executable(lid_lrc main_lid_lrc.cu ${SOURCE_FILES})

add_executable(router_analysis main_router_analysis.cpp ${SOURCE_FILES})
