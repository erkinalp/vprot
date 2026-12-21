cmake_minimum_required(VERSION 3.24)
project(bc2_metal_core LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 17)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)

# Locate nanobind CMake directory from the active Python environment.
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE NANOBIND_CMAKE_DIR
  RESULT_VARIABLE NANOBIND_RC
)
if(NOT NANOBIND_RC EQUAL 0)
  message(FATAL_ERROR "nanobind not found in ${Python_EXECUTABLE}. Install nanobind first.")
endif()
list(APPEND CMAKE_PREFIX_PATH "${NANOBIND_CMAKE_DIR}")
find_package(nanobind CONFIG REQUIRED)

# Locate XLA FFI headers from jaxlib.
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import jax.ffi; print(jax.ffi.include_dir())"
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE XLA_FFI_INCLUDE_DIR
  RESULT_VARIABLE XLA_FFI_RC
)
if(NOT XLA_FFI_RC EQUAL 0 OR NOT EXISTS "${XLA_FFI_INCLUDE_DIR}/xla/ffi/api/ffi.h")
  message(FATAL_ERROR "Could not locate xla/ffi/api/ffi.h via jax.ffi.include_dir()")
endif()

set(VPROT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
set(EMBED_MSL "${VPROT_ROOT}/csrc/metal/common/embed_msl.py")

# Embed common_ops.metal and af2_metal.metal into generated C++ sources.
set(COMMON_OPS_MSL_CPP "${CMAKE_CURRENT_BINARY_DIR}/common_ops_msl.cpp")
add_custom_command(
  OUTPUT "${COMMON_OPS_MSL_CPP}"
  COMMAND "${Python_EXECUTABLE}" "${EMBED_MSL}"
          COMMON_OPS_MSL
          "${VPROT_ROOT}/csrc/metal/common/common_ops.metal"
          "${COMMON_OPS_MSL_CPP}"
  DEPENDS "${VPROT_ROOT}/csrc/metal/common/common_ops.metal" "${EMBED_MSL}"
  COMMENT "Embedding common_ops.metal for bc2 Metal _core"
)

set(AF2_METAL_MSL_CPP "${CMAKE_CURRENT_BINARY_DIR}/af2_metal_msl.cpp")
add_custom_command(
  OUTPUT "${AF2_METAL_MSL_CPP}"
  COMMAND "${Python_EXECUTABLE}" "${EMBED_MSL}"
          --multi --ns bc2::af2m
          AF2_METAL_MSL
          "${AF2_METAL_MSL_CPP}"
          "${CMAKE_CURRENT_SOURCE_DIR}/af2_metal.metal"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/af2_metal.metal" "${EMBED_MSL}"
  COMMENT "Embedding af2_metal.metal for bc2 Metal _core"
)

nanobind_add_module(
  _core
  STABLE_ABI
  NB_STATIC
  "${VPROT_ROOT}/csrc/cuda/bindcraft2/src/bindings.cpp"
  "${VPROT_ROOT}/csrc/metal/common/metal_ctx.mm"
  "${COMMON_OPS_MSL_CPP}"
  "${CMAKE_CURRENT_SOURCE_DIR}/af2_metal_engine.mm"
  "${CMAKE_CURRENT_SOURCE_DIR}/bc2_metal_ffi.mm"
  "${AF2_METAL_MSL_CPP}"
)

target_include_directories(_core PRIVATE
  "${VPROT_ROOT}/csrc/cuda/bindcraft2/include"
  "${VPROT_ROOT}/csrc/common"
  "${VPROT_ROOT}/csrc/metal/common"
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_BINARY_DIR}"
  "${XLA_FFI_INCLUDE_DIR}"
)

target_compile_options(_core PRIVATE
  $<$<COMPILE_LANGUAGE:OBJCXX>:-O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
)

target_link_libraries(_core PRIVATE
  "-framework Metal"
  "-framework MetalPerformanceShaders"
  "-framework Foundation"
)

set_target_properties(_core PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${VPROT_ROOT}/vprot/design/bindcraft2"
)
