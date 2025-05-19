
file(GLOB_RECURSE SRC "${CMAKE_CURRENT_SOURCE_DIR}/*.cu" "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
list(FILTER SRC EXCLUDE REGEX "main_.*\\.[cpp|cu]")
message("src files: ${SRC}")
set(SOURCE_FILES "${SRC}" CACHE STRING INTERNAL FORCE)

add_executable(hello_world main_helloworld.cu ${SOURCE_FILES})
add_executable(build_index main_build_index.cpp ${SOURCE_FILES})