#pragma once

// Apple Silicon Metal shim for csrc/common/serve_ipc.hpp.
// Allows csrc/common/serve_ipc.hpp to be compiled verbatim on macOS without
// modifying any CUDA source files under csrc/common/.

#include <cstddef>

using cudaError_t = int;
inline constexpr cudaError_t cudaSuccess = 0;

namespace cudesign {
namespace metal {
void query_metal_memory_bytes(size_t* free_bytes, size_t* total_bytes);
}  // namespace metal
}  // namespace cudesign

inline cudaError_t cudaMemGetInfo(size_t* free_bytes, size_t* total_bytes) {
    cudesign::metal::query_metal_memory_bytes(free_bytes, total_bytes);
    return cudaSuccess;
}
