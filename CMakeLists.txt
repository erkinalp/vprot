cmake_minimum_required(VERSION 3.24)
project(vprot LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "80;89;90;120;121")
endif()

option(CUDESIGN_BUILD_BOLTZGEN "Build native CUDA BoltzGen engine" ON)
option(CUDESIGN_BUILD_RFANTIBODY "Build native CUDA RFantibody engine" ON)
option(CUDESIGN_BUILD_MPNN "Build native CUDA ProteinMPNN / BoltzIF engine" ON)
option(CUDESIGN_BUILD_RELAX "Build native CUDA Amber99SB GPU relaxer (omm-relax)" ON)
option(CUDESIGN_STATIC_CUDART "Link CUDA runtime statically for portable prebuilt binaries" ON)
option(CUDESIGN_BUILD_PYTHON "Build nanobind Python bindings" OFF)

find_package(CUDAToolkit REQUIRED)
set(CMAKE_BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")
if(CUDESIGN_STATIC_CUDART)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  set(CUDESIGN_CUDART_TARGET CUDA::cudart_static)
else()
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
  set(CUDESIGN_CUDART_TARGET CUDA::cudart)
endif()

add_library(cudesign_common INTERFACE)
target_include_directories(cudesign_common INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}/csrc/common"
  "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/common"
)
if(CUDESIGN_BUILD_BOLTZGEN)
  target_include_directories(cudesign_common INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/colabfold-cuda/af3/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/colabfold-cuda/grad"
  )
endif()
target_link_libraries(cudesign_common INTERFACE
  ${CUDESIGN_CUDART_TARGET}
  CUDA::cublas
  CUDA::cublasLt
  ${CMAKE_DL_LIBS}
)
target_compile_definitions(cudesign_common INTERFACE VPROT_CUDA_BACKEND=1)
target_compile_options(cudesign_common INTERFACE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

add_executable(cudesign-test-vmm
  csrc/cuda/common/test_vmm_main.cu
)
target_link_libraries(cudesign-test-vmm PRIVATE cudesign_common)
target_compile_options(cudesign-test-vmm PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

if(CUDESIGN_BUILD_MPNN)
  add_library(cudesign_mpnn STATIC
    csrc/cuda/mpnn/mpnn.cu
  )
  target_include_directories(cudesign_mpnn PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/mpnn"
  )
  target_link_libraries(cudesign_mpnn PUBLIC cudesign_common)
  target_compile_options(cudesign_mpnn PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )

  add_executable(cudesign-mpnn
    csrc/cuda/mpnn/main.cu
  )
  target_link_libraries(cudesign-mpnn PRIVATE cudesign_mpnn)
endif()

if(CUDESIGN_BUILD_RFANTIBODY)
  add_library(cudesign_rfantibody STATIC
    csrc/cuda/rfantibody/se3.cu
    csrc/cuda/rfantibody/rf2_engine.cu
    csrc/cuda/rfantibody/rfdiff_engine.cu
  )
  target_include_directories(cudesign_rfantibody PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/rfantibody"
  )
  target_link_libraries(cudesign_rfantibody PUBLIC cudesign_common)
  target_compile_options(cudesign_rfantibody PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )

  add_executable(cudesign-test-se3
    csrc/cuda/rfantibody/test_se3_main.cu
  )
  target_link_libraries(cudesign-test-se3 PRIVATE cudesign_rfantibody)

  add_executable(cudesign-rf2
    csrc/cuda/rfantibody/rf2_main.cu
  )
  target_link_libraries(cudesign-rf2 PRIVATE cudesign_rfantibody)

  add_executable(cudesign-rfdiff
    csrc/cuda/rfantibody/rfdiff_main.cu
  )
  target_link_libraries(cudesign-rfdiff PRIVATE cudesign_rfantibody)

  if(CUDESIGN_BUILD_MPNN)
    add_executable(cudesign-rfab
      csrc/cuda/rfantibody/pipeline_main.cu
    )
    target_link_libraries(cudesign-rfab PRIVATE cudesign_rfantibody cudesign_mpnn)
  endif()
endif()

if(CUDESIGN_BUILD_BOLTZGEN)
  add_library(cudesign_boltzgen STATIC
    csrc/cuda/boltzgen/boltz_embedder.cu
    csrc/cuda/boltzgen/boltzif_engine.cu
    csrc/cuda/boltzgen/boltzgen_trunk.cu
    csrc/cuda/boltzgen/boltzgen_diffusion.cu
  )
  target_include_directories(cudesign_boltzgen PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/boltzgen"
  )
  target_link_libraries(cudesign_boltzgen PUBLIC cudesign_common)
  target_compile_options(cudesign_boltzgen PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )

  add_executable(cudesign-boltzif
    csrc/cuda/boltzgen/boltzif_main.cu
  )
  target_link_libraries(cudesign-boltzif PRIVATE cudesign_boltzgen)

  add_executable(cudesign-boltzgen
    csrc/cuda/boltzgen/boltzgen_main.cu
  )
  target_link_libraries(cudesign-boltzgen PRIVATE cudesign_boltzgen)
endif()

if(CUDESIGN_BUILD_RELAX AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/colabfold-cuda/omm/relax/pipeline.h")
  add_executable(cudesign-relax
    csrc/cuda/relax/relax_main.cu
    third_party/colabfold-cuda/omm/relax/lbfgs/lbfgs.cpp
  )
  target_include_directories(cudesign-relax PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/common"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/common"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/colabfold-cuda/omm/relax"
  )
  target_compile_definitions(cudesign-relax PRIVATE VPROT_CUDA_BACKEND=1)
  target_link_libraries(cudesign-relax PRIVATE ${CUDESIGN_CUDART_TARGET} ${CMAKE_DL_LIBS})
  target_compile_options(cudesign-relax PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )
endif()

message(STATUS "vProt configured for CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
