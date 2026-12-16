cmake_minimum_required(VERSION 3.24)
project(cuDesign LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "80;89;90;120")
endif()

option(CUDESIGN_BUILD_BOLTZGEN "Build native CUDA BoltzGen engine" ON)
option(CUDESIGN_BUILD_RFANTIBODY "Build native CUDA RFantibody engine" ON)
option(CUDESIGN_BUILD_MPNN "Build native CUDA ProteinMPNN / BoltzIF engine" ON)
option(CUDESIGN_BUILD_PYTHON "Build nanobind Python bindings" OFF)

find_package(CUDAToolkit REQUIRED)

add_library(cudesign_common INTERFACE)
target_include_directories(cudesign_common INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}/csrc/common"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/colabfold-cuda/af3/src"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/colabfold-cuda/grad"
)
target_link_libraries(cudesign_common INTERFACE
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
)

message(STATUS "cuDesign configured for CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
