cmake_minimum_required(VERSION 3.15)
project(qibotn_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG" CACHE STRING "" FORCE)

find_package(pybind11 REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(OpenMP QUIET)

pybind11_add_module(qibotn_cpp
    src/mps_simulator.cpp
    src/bindings.cpp
)

target_include_directories(qibotn_cpp PRIVATE src)
target_link_libraries(qibotn_cpp PRIVATE Eigen3::Eigen)

if(OpenMP_CXX_FOUND)
    target_link_libraries(qibotn_cpp PRIVATE OpenMP::OpenMP_CXX)
endif()
