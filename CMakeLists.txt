cmake_minimum_required(VERSION 3.24)

if(APPLE)
  project(vprot LANGUAGES CXX OBJCXX)
else()
  project(vprot LANGUAGES CXX CUDA)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(VPROT_BUILD_BOLTZGEN "Build native BoltzGen / BoltzIF engine" ON)
option(VPROT_BUILD_RFANTIBODY "Build native RFantibody engine" ON)
option(VPROT_BUILD_MPNN "Build native ProteinMPNN / AbMPNN engine" ON)
option(VPROT_BUILD_RELAX "Build native Amber99SB GPU relaxer (omm-relax)" ON)
option(VPROT_STATIC_CUDART "Link CUDA runtime statically for portable prebuilt binaries" ON)
option(VPROT_BUILD_PYTHON "Build nanobind Python bindings" OFF)

if(APPLE)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)

  function(vprot_embed_metal out_cpp symbol_name metal_file)
    set(abs_metal "${CMAKE_CURRENT_SOURCE_DIR}/${metal_file}")
    set(gen_cpp "${CMAKE_CURRENT_BINARY_DIR}/generated/${out_cpp}")
    add_custom_command(
      OUTPUT "${gen_cpp}"
      COMMAND "${Python3_EXECUTABLE}"
              "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/common/embed_msl.py"
              "${symbol_name}" "${abs_metal}" "${gen_cpp}"
      DEPENDS "${abs_metal}" "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/common/embed_msl.py"
      COMMENT "Embedding Metal shader ${metal_file} -> ${symbol_name}"
      VERBATIM
    )
    set(${out_cpp}_PATH "${gen_cpp}" PARENT_SCOPE)
  endfunction()

  vprot_embed_metal(common_ops_msl.cpp COMMON_OPS_MSL csrc/metal/common/common_ops.metal)

  add_library(vprot_metal_common STATIC
    csrc/metal/common/metal_ctx.mm
    "${common_ops_msl.cpp_PATH}"
  )
  target_include_directories(vprot_metal_common PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/common"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/common"
  )
  target_compile_definitions(vprot_metal_common PUBLIC VPROT_METAL_BACKEND=1)
  target_compile_options(vprot_metal_common PRIVATE
    $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wno-unused-function>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )
  target_link_libraries(vprot_metal_common PUBLIC
    "-framework Metal"
    "-framework MetalPerformanceShaders"
    "-framework Foundation"
  )

  if(VPROT_BUILD_MPNN)
    vprot_embed_metal(mpnn_metal_msl.cpp MPNN_METAL_MSL csrc/metal/mpnn/mpnn_metal.metal)
    add_library(vprot_mpnn STATIC
      csrc/metal/mpnn/mpnn_metal.mm
      "${mpnn_metal_msl.cpp_PATH}"
    )
    target_include_directories(vprot_mpnn PUBLIC
      "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/mpnn"
    )
    target_link_libraries(vprot_mpnn PUBLIC vprot_metal_common)
    target_compile_options(vprot_mpnn PRIVATE
      $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wno-unused-function>
      $<$<COMPILE_LANGUAGE:CXX>:-O3>
    )

    add_executable(vprot-mpnn
      csrc/metal/mpnn/mpnn_main.mm
    )
    target_link_libraries(vprot-mpnn PRIVATE vprot_mpnn)
    target_compile_options(vprot-mpnn PRIVATE
      $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc>
    )
  endif()

  if(VPROT_BUILD_BOLTZGEN)
    vprot_embed_metal(boltz_embedder_msl.cpp BOLTZ_EMBEDDER_METAL_MSL csrc/metal/boltzgen/boltz_embedder_metal.metal)
    vprot_embed_metal(boltzif_metal_msl.cpp BOLTZIF_METAL_MSL csrc/metal/boltzgen/boltzif_metal.metal)
    add_library(vprot_boltzif STATIC
      csrc/metal/boltzgen/boltz_embedder_metal.mm
      csrc/metal/boltzgen/boltzif_metal.mm
      "${boltz_embedder_msl.cpp_PATH}"
      "${boltzif_metal_msl.cpp_PATH}"
    )
    target_include_directories(vprot_boltzif PUBLIC
      "${CMAKE_CURRENT_SOURCE_DIR}/csrc/metal/boltzgen"
    )
    target_link_libraries(vprot_boltzif PUBLIC vprot_metal_common)
    target_compile_options(vprot_boltzif PRIVATE
      $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wno-unused-function>
      $<$<COMPILE_LANGUAGE:CXX>:-O3>
    )

    add_executable(vprot-boltzif
      csrc/metal/boltzgen/boltzif_main.mm
    )
    target_link_libraries(vprot-boltzif PRIVATE vprot_boltzif)
    target_compile_options(vprot-boltzif PRIVATE
      $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc>
    )
  endif()

  message(STATUS "vProt configured for Apple Silicon Metal backend (arm64)")
  return()
endif()

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "80;89;90;120;121")
endif()

find_package(CUDAToolkit REQUIRED)
set(CMAKE_BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")
if(VPROT_STATIC_CUDART)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  set(VPROT_CUDART_TARGET CUDA::cudart_static)
else()
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
  set(VPROT_CUDART_TARGET CUDA::cudart)
endif()

add_library(vprot_common INTERFACE)
target_include_directories(vprot_common INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}/csrc/common"
  "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/common"
)
if(VPROT_BUILD_BOLTZGEN)
  target_include_directories(vprot_common INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/colabfold-cuda/af3/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/colabfold-cuda/grad"
  )
endif()
target_link_libraries(vprot_common INTERFACE
  ${VPROT_CUDART_TARGET}
  CUDA::cublas
  CUDA::cublasLt
  ${CMAKE_DL_LIBS}
)
target_compile_definitions(vprot_common INTERFACE VPROT_CUDA_BACKEND=1)
target_compile_options(vprot_common INTERFACE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

add_executable(vprot-test-vmm
  csrc/cuda/common/test_vmm_main.cu
)
target_link_libraries(vprot-test-vmm PRIVATE vprot_common)
target_compile_options(vprot-test-vmm PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

if(VPROT_BUILD_MPNN)
  add_library(vprot_mpnn STATIC
    csrc/cuda/mpnn/mpnn.cu
  )
  target_include_directories(vprot_mpnn PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/mpnn"
  )
  target_link_libraries(vprot_mpnn PUBLIC vprot_common)
  target_compile_options(vprot_mpnn PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )

  add_executable(vprot-mpnn
    csrc/cuda/mpnn/main.cu
  )
  target_link_libraries(vprot-mpnn PRIVATE vprot_mpnn)
endif()

if(VPROT_BUILD_RFANTIBODY)
  add_library(vprot_rfantibody STATIC
    csrc/cuda/rfantibody/se3.cu
    csrc/cuda/rfantibody/rf2_engine.cu
    csrc/cuda/rfantibody/rfdiff_engine.cu
  )
  target_include_directories(vprot_rfantibody PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/rfantibody"
  )
  target_link_libraries(vprot_rfantibody PUBLIC vprot_common)
  target_compile_options(vprot_rfantibody PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )

  add_executable(vprot-test-se3
    csrc/cuda/rfantibody/test_se3_main.cu
  )
  target_link_libraries(vprot-test-se3 PRIVATE vprot_rfantibody)

  add_executable(vprot-rf2
    csrc/cuda/rfantibody/rf2_main.cu
  )
  target_link_libraries(vprot-rf2 PRIVATE vprot_rfantibody)

  add_executable(vprot-rfdiff
    csrc/cuda/rfantibody/rfdiff_main.cu
  )
  target_link_libraries(vprot-rfdiff PRIVATE vprot_rfantibody)

  if(VPROT_BUILD_MPNN)
    add_executable(vprot-rfab
      csrc/cuda/rfantibody/pipeline_main.cu
    )
    target_link_libraries(vprot-rfab PRIVATE vprot_rfantibody vprot_mpnn)
  endif()
endif()

if(VPROT_BUILD_BOLTZGEN)
  add_library(vprot_boltzgen STATIC
    csrc/cuda/boltzgen/boltz_embedder.cu
    csrc/cuda/boltzgen/boltzif_engine.cu
    csrc/cuda/boltzgen/boltzgen_trunk.cu
    csrc/cuda/boltzgen/boltzgen_diffusion.cu
  )
  target_include_directories(vprot_boltzgen PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/boltzgen"
  )
  target_link_libraries(vprot_boltzgen PUBLIC vprot_common)
  target_compile_options(vprot_boltzgen PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )

  add_executable(vprot-boltzif
    csrc/cuda/boltzgen/boltzif_main.cu
  )
  target_link_libraries(vprot-boltzif PRIVATE vprot_boltzgen)

  add_executable(vprot-boltzgen
    csrc/cuda/boltzgen/boltzgen_main.cu
  )
  target_link_libraries(vprot-boltzgen PRIVATE vprot_boltzgen)
endif()

if(VPROT_BUILD_RELAX AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/colabfold-cuda/omm/relax/pipeline.h")
  add_executable(vprot-relax
    csrc/cuda/relax/relax_main.cu
    third_party/colabfold-cuda/omm/relax/lbfgs/lbfgs.cpp
  )
  target_include_directories(vprot-relax PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/common"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cuda/common"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/colabfold-cuda/omm/relax"
  )
  target_compile_definitions(vprot-relax PRIVATE VPROT_CUDA_BACKEND=1)
  target_link_libraries(vprot-relax PRIVATE ${VPROT_CUDART_TARGET} ${CMAKE_DL_LIBS})
  target_compile_options(vprot-relax PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
  )
endif()

message(STATUS "vProt configured for CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
