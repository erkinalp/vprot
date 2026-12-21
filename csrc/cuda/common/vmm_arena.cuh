#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace cudesign {

// Dynamically resolved CUDA Driver API entry points for Virtual Memory Management (VMM).
// Avoids link-time dependency on libcuda.so so static-cudart manylinux binaries stay portable.
struct VmmDriverApi {
    using CuInitFn = CUresult(CUDAAPI*)(unsigned int);
    using CuDeviceGetFn = CUresult(CUDAAPI*)(CUdevice*, int);
    using CuDeviceGetAttributeFn = CUresult(CUDAAPI*)(int*, CUdevice_attribute, CUdevice);
    using CuMemGetAllocationGranularityFn = CUresult(CUDAAPI*)(
        size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
    using CuMemAddressReserveFn = CUresult(CUDAAPI*)(
        CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
    using CuMemAddressFreeFn = CUresult(CUDAAPI*)(CUdeviceptr, size_t);
    using CuMemCreateFn = CUresult(CUDAAPI*)(
        CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
    using CuMemMapFn = CUresult(CUDAAPI*)(
        CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
    using CuMemSetAccessFn = CUresult(CUDAAPI*)(
        CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);
    using CuMemUnmapFn = CUresult(CUDAAPI*)(CUdeviceptr, size_t);
    using CuMemReleaseFn = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle);

    bool available = false;
    CuInitFn cuInit = nullptr;
    CuDeviceGetFn cuDeviceGet = nullptr;
    CuDeviceGetAttributeFn cuDeviceGetAttribute = nullptr;
    CuMemGetAllocationGranularityFn cuMemGetAllocationGranularity = nullptr;
    CuMemAddressReserveFn cuMemAddressReserve = nullptr;
    CuMemAddressFreeFn cuMemAddressFree = nullptr;
    CuMemCreateFn cuMemCreate = nullptr;
    CuMemMapFn cuMemMap = nullptr;
    CuMemSetAccessFn cuMemSetAccess = nullptr;
    CuMemUnmapFn cuMemUnmap = nullptr;
    CuMemReleaseFn cuMemRelease = nullptr;

    static const VmmDriverApi& instance() {
        static VmmDriverApi api = load();
        return api;
    }

private:
    static VmmDriverApi load() {
        VmmDriverApi api;
        const char* disable = std::getenv("CUDESIGN_DISABLE_VMM");
        if (disable && (disable[0] == '1' || disable[0] == 't' || disable[0] == 'T')) {
            return api;
        }
        void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) lib = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) return api;

        auto sym = [lib](const char* name) -> void* { return dlsym(lib, name); };
        api.cuInit = reinterpret_cast<CuInitFn>(sym("cuInit"));
        api.cuDeviceGet = reinterpret_cast<CuDeviceGetFn>(sym("cuDeviceGet"));
        api.cuDeviceGetAttribute = reinterpret_cast<CuDeviceGetAttributeFn>(sym("cuDeviceGetAttribute"));
        api.cuMemGetAllocationGranularity =
            reinterpret_cast<CuMemGetAllocationGranularityFn>(sym("cuMemGetAllocationGranularity"));
        api.cuMemAddressReserve = reinterpret_cast<CuMemAddressReserveFn>(sym("cuMemAddressReserve"));
        api.cuMemAddressFree = reinterpret_cast<CuMemAddressFreeFn>(sym("cuMemAddressFree"));
        api.cuMemCreate = reinterpret_cast<CuMemCreateFn>(sym("cuMemCreate"));
        api.cuMemMap = reinterpret_cast<CuMemMapFn>(sym("cuMemMap"));
        api.cuMemSetAccess = reinterpret_cast<CuMemSetAccessFn>(sym("cuMemSetAccess"));
        api.cuMemUnmap = reinterpret_cast<CuMemUnmapFn>(sym("cuMemUnmap"));
        api.cuMemRelease = reinterpret_cast<CuMemReleaseFn>(sym("cuMemRelease"));

        api.available = api.cuInit && api.cuDeviceGet && api.cuDeviceGetAttribute &&
                        api.cuMemGetAllocationGranularity && api.cuMemAddressReserve &&
                        api.cuMemAddressFree && api.cuMemCreate && api.cuMemMap &&
                        api.cuMemSetAccess && api.cuMemUnmap && api.cuMemRelease;
        return api;
    }
};

struct VmmStats {
    bool vmm_active = false;
    size_t granularity_bytes = 0;
    size_t va_reserved_bytes = 0;
    size_t physical_mapped_bytes = 0;
    size_t current_used_bytes = 0;
    size_t peak_used_bytes = 0;
    size_t num_chunks = 0;
    uint64_t grow_events = 0;
    uint64_t trim_events = 0;
    uint64_t mapping_epoch = 0;
};

// RAII guard switching active CUDA device for multi-device VMM safety.
struct ScopedCudaDevice {
    int prev_dev = -1;
    bool switched = false;
    explicit ScopedCudaDevice(int target_dev) {
        if (target_dev < 0) return;
        int cur = -1;
        if (cudaGetDevice(&cur) == cudaSuccess && cur != target_dev) {
            if (cudaSetDevice(target_dev) == cudaSuccess) {
                prev_dev = cur;
                switched = true;
            }
        }
    }
    ~ScopedCudaDevice() {
        if (switched && prev_dev >= 0) {
            cudaSetDevice(prev_dev);
        }
    }
    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
};

// CUDA VMM-backed contiguous virtual-address scratch arena.
//
// Key properties:
//   1. Reserves a large contiguous virtual address range (default 8 GiB, zero physical VRAM).
//   2. Maps physical 2 MiB-aligned chunks on demand via cuMemCreate/cuMemMap/cuMemSetAccess.
//   3. Growing the arena NEVER relocates base() -> captured CUDA Graphs stay valid across growth!
//   4. trim_physical(keep_bytes) unmaps and frees tail physical pages back to the GPU driver
//      without fragmenting cudaMalloc or releasing the reserved VA range.
//   5. Gracefully falls back to cudaMalloc if CUDA VMM is unavailable on the host/driver.
class VmmArena {
public:
    static constexpr size_t kDefaultVaReserveBytes = 8ULL << 30;   // 8 GiB VA space (0 physical)
    static constexpr size_t kDefaultChunkStepBytes = 16ULL << 20;  // 16 MiB trim granularity

    explicit VmmArena(size_t va_reserve_bytes = 0) : requested_va_bytes_(va_reserve_bytes) {}
    ~VmmArena() { release(); }

    VmmArena(const VmmArena&) = delete;
    VmmArena& operator=(const VmmArena&) = delete;

    void reserve(size_t bytes) {
        if (bytes == 0) return;
        if (!initialized_) {
            init_device_and_va(bytes);
        }

        if (vmm_active_) {
            if (bytes <= mapped_bytes_) return;
            if (bytes > va_reserved_bytes_) {
                if (mapped_bytes_ == 0) {
                    release();
                    size_t doubled = (bytes > std::numeric_limits<size_t>::max() / 2)
                                         ? bytes
                                         : (bytes * 2);
                    requested_va_bytes_ = std::max(doubled, kDefaultVaReserveBytes);
                    init_device_and_va(bytes);
                } else {
                    if (offset_ > 0) {
                        throw std::runtime_error(
                            "VmmArena: cannot fall back from VMM to cudaMalloc while live allocations exist");
                    }
                    fprintf(stderr,
                            "[VmmArena] Requested %zu bytes exceeds VA reservation (%zu bytes); "
                            "falling back to cudaMalloc\n",
                            bytes, va_reserved_bytes_);
                    fallback_from_vmm(bytes);
                    return;
                }
            }
            if (vmm_active_) {
                grow_vmm_to(bytes);
                return;
            }
        }

        // Fallback cudaMalloc path
        if (bytes <= mapped_bytes_) return;
        if (offset_ > 0) {
            throw std::runtime_error(
                "VmmArena fallback: cannot reallocate cudaMalloc buffer while live allocations exist");
        }
        ScopedCudaDevice dev_guard(device_id_);
        if (base_) {
            cudaError_t serr = cudaDeviceSynchronize();
            if (serr != cudaSuccess) {
                throw std::runtime_error(std::string("VmmArena sync failed: ") + cudaGetErrorString(serr));
            }
            cudaFree(base_);
            base_ = nullptr;
            mapped_bytes_ = 0;
        }
        cudaError_t err = cudaMalloc(&base_, bytes);
        if (err != cudaSuccess) {
            throw std::runtime_error("VmmArena fallback cudaMalloc(" + std::to_string(bytes) +
                                     ") failed: " + cudaGetErrorString(err));
        }
        mapped_bytes_ = bytes;
        offset_ = 0;
        ++grow_events_;
        ++mapping_epoch_;
    }

    void reset() { offset_ = 0; }

    void set_used(size_t pos) {
        if (pos > mapped_bytes_) {
            throw std::out_of_range("VmmArena::set_used exceeds mapped_bytes");
        }
        offset_ = pos;
        if (offset_ > peak_used_) peak_used_ = offset_;
    }

    template <typename T>
    T* alloc(size_t count) {
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
            throw std::overflow_error("VmmArena::alloc byte size overflow");
        }
        size_t bytes = count * sizeof(T);
        if (offset_ > std::numeric_limits<size_t>::max() - 255) {
            throw std::overflow_error("VmmArena::alloc alignment overflow");
        }
        size_t aligned = (offset_ + 255) & ~size_t(255);
        if (bytes > std::numeric_limits<size_t>::max() - aligned) {
            throw std::overflow_error("VmmArena::alloc offset+bytes overflow");
        }
        size_t need = aligned + bytes;
        if (need > mapped_bytes_) {
            if (vmm_active_ && need <= va_reserved_bytes_) {
                // Guard against calling VMM driver allocation APIs during CUDA Graph capture
                cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(cudaStreamLegacy, &cap_status) == cudaSuccess &&
                    cap_status != cudaStreamCaptureStatusNone) {
                    throw std::runtime_error(
                        "VmmArena::alloc attempted to grow during active CUDA Graph capture; pre-reserve enough scratch");
                }
                grow_vmm_to(need);
            } else {
                throw std::runtime_error(
                    "DeviceArena overflow: need " + std::to_string(need) +
                    " bytes, mapped " + std::to_string(mapped_bytes_) + " bytes");
            }
        }
        T* ptr = reinterpret_cast<T*>(static_cast<uint8_t*>(base_) + aligned);
        offset_ = need;
        if (offset_ > peak_used_) peak_used_ = offset_;
        return ptr;
    }

    // Reclaim physical VRAM above keep_bytes back to the GPU driver.
    // Synchronizes device_id_ before unmapping so no in-flight kernels touch unmapped pages.
    // Returns physical bytes reclaimed.
    size_t trim_physical(size_t keep_bytes = 0) {
        if (!initialized_) return 0;
        size_t keep_floor = std::max(keep_bytes, offset_);
        ScopedCudaDevice dev_guard(device_id_);

        if (vmm_active_) {
            size_t target = keep_floor == 0 ? 0 : align_up(keep_floor, granularity_);
            if (target >= mapped_bytes_) return 0;

            size_t new_count = chunks_.size();
            while (new_count > 0 && chunks_[new_count - 1].offset >= target) {
                --new_count;
            }
            if (new_count == chunks_.size()) return 0;

            cudaError_t serr = cudaDeviceSynchronize();
            if (serr != cudaSuccess) {
                throw std::runtime_error(std::string("VmmArena::trim_physical sync failed: ") +
                                         cudaGetErrorString(serr));
            }
            const auto& api = VmmDriverApi::instance();
            size_t reclaimed = 0;
            size_t actual_count = chunks_.size();
            for (size_t i = chunks_.size(); i > new_count; --i) {
                const auto& ch = chunks_[i - 1];
                CUresult ur = api.cuMemUnmap(va_base_ + ch.offset, ch.size);
                if (ur != CUDA_SUCCESS) {
                    fprintf(stderr, "VmmArena::trim_physical cuMemUnmap failed (CUresult=%d)\n",
                            static_cast<int>(ur));
                    break;
                }
                CUresult rr = api.cuMemRelease(ch.handle);
                if (rr != CUDA_SUCCESS) {
                    fprintf(stderr, "VmmArena::trim_physical cuMemRelease failed (CUresult=%d)\n",
                            static_cast<int>(rr));
                }
                reclaimed += ch.size;
                actual_count = i - 1;
            }
            if (actual_count != chunks_.size()) {
                chunks_.resize(actual_count);
                mapped_bytes_ = chunks_.empty() ? 0 : (chunks_.back().offset + chunks_.back().size);
                ++trim_events_;
                ++mapping_epoch_;
            }
            return reclaimed;
        }

        // Fallback cudaMalloc path: only release if keep_floor == 0
        if (keep_floor == 0 && base_) {
            cudaError_t serr = cudaDeviceSynchronize();
            if (serr != cudaSuccess) {
                throw std::runtime_error(std::string("VmmArena::trim_physical sync failed: ") +
                                         cudaGetErrorString(serr));
            }
            size_t reclaimed = mapped_bytes_;
            cudaFree(base_);
            base_ = nullptr;
            mapped_bytes_ = 0;
            offset_ = 0;
            ++trim_events_;
            ++mapping_epoch_;
            return reclaimed;
        }
        return 0;
    }

    size_t used() const { return offset_; }
    size_t capacity() const { return mapped_bytes_; }
    size_t mapped_bytes() const { return mapped_bytes_; }
    size_t va_reserved_bytes() const { return va_reserved_bytes_; }
    size_t peak_used_bytes() const { return peak_used_; }
    size_t granularity() const { return granularity_; }
    size_t num_chunks() const { return chunks_.size(); }
    bool vmm_active() const { return vmm_active_; }
    uint64_t mapping_epoch() const { return mapping_epoch_; }
    const void* base() const { return base_; }

    VmmStats stats() const {
        VmmStats s;
        s.vmm_active = vmm_active_;
        s.granularity_bytes = granularity_;
        s.va_reserved_bytes = va_reserved_bytes_;
        s.physical_mapped_bytes = mapped_bytes_;
        s.current_used_bytes = offset_;
        s.peak_used_bytes = peak_used_;
        s.num_chunks = chunks_.size();
        s.grow_events = grow_events_;
        s.trim_events = trim_events_;
        s.mapping_epoch = mapping_epoch_;
        return s;
    }

    void release() {
        if (!initialized_) return;
        ScopedCudaDevice dev_guard(device_id_);
        if (vmm_active_) {
            const auto& api = VmmDriverApi::instance();
            if (!chunks_.empty()) {
                cudaDeviceSynchronize();
                for (auto it = chunks_.rbegin(); it != chunks_.rend(); ++it) {
                    api.cuMemUnmap(va_base_ + it->offset, it->size);
                    api.cuMemRelease(it->handle);
                }
                chunks_.clear();
            }
            if (va_base_ != 0 && va_reserved_bytes_ > 0) {
                api.cuMemAddressFree(va_base_, va_reserved_bytes_);
                va_base_ = 0;
            }
        } else if (base_) {
            cudaDeviceSynchronize();
            cudaFree(base_);
        }
        base_ = nullptr;
        va_reserved_bytes_ = 0;
        mapped_bytes_ = 0;
        offset_ = 0;
        vmm_active_ = false;
        initialized_ = false;
        ++mapping_epoch_;
    }

private:
    struct VmmChunk {
        CUmemGenericAllocationHandle handle = 0;
        size_t offset = 0;
        size_t size = 0;
    };

    static size_t align_up(size_t val, size_t gran) {
        if (gran <= 1) return val;
        if (val > std::numeric_limits<size_t>::max() - (gran - 1)) {
            throw std::overflow_error("VmmArena::align_up overflow");
        }
        return ((val + gran - 1) / gran) * gran;
    }

    void init_device_and_va(size_t min_bytes) {
        initialized_ = true;
        vmm_active_ = false;
        granularity_ = 0;
        va_base_ = 0;
        va_reserved_bytes_ = 0;
        mapped_bytes_ = 0;

        // Ensure runtime primary context is active on the current device
        if (cudaFree(nullptr) != cudaSuccess) return;
        int dev_id = 0;
        if (cudaGetDevice(&dev_id) != cudaSuccess) return;
        device_id_ = dev_id;

        const auto& api = VmmDriverApi::instance();
        if (!api.available) return;
        if (api.cuInit(0) != CUDA_SUCCESS) return;

        CUdevice cu_dev = 0;
        if (api.cuDeviceGet(&cu_dev, dev_id) != CUDA_SUCCESS) return;

        int vmm_supported = 0;
        if (api.cuDeviceGetAttribute(&vmm_supported,
                                     CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                                     cu_dev) != CUDA_SUCCESS ||
            !vmm_supported) {
            return;
        }

        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev_id;

        size_t gran = 0;
        if (api.cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) !=
                CUDA_SUCCESS ||
            gran == 0) {
            return;
        }
        granularity_ = gran;

        size_t min_aligned = align_up(min_bytes, granularity_);
        size_t va_req = requested_va_bytes_;
        if (va_req == 0) {
            va_req = kDefaultVaReserveBytes;
            if (const char* env_gb = std::getenv("CUDESIGN_VMM_VA_GB")) {
                char* endp = nullptr;
                long gb = std::strtol(env_gb, &endp, 10);
                if (endp != env_gb && *endp == '\0' && gb >= 1 && gb <= 256) {
                    va_req = static_cast<size_t>(gb) << 30;
                }
            }
        }
        va_req = std::max(align_up(va_req, granularity_), min_aligned);

        // Try requested VA size, stepping down gently and always attempting min_aligned once
        CUdeviceptr ptr = 0;
        CUresult res = CUDA_ERROR_OUT_OF_MEMORY;
        while (true) {
            res = api.cuMemAddressReserve(&ptr, va_req, granularity_, 0, 0);
            if (res == CUDA_SUCCESS) break;
            if (va_req <= min_aligned) break;
            size_t next_va = align_up(va_req / 2, granularity_);
            if (next_va < min_aligned) next_va = min_aligned;
            if (next_va >= va_req) break;
            va_req = next_va;
        }
        if (res != CUDA_SUCCESS) {
            return;  // Fallback to cudaMalloc seamlessly
        }

        va_base_ = ptr;
        va_reserved_bytes_ = va_req;
        base_ = reinterpret_cast<void*>(va_base_);
        vmm_active_ = true;
    }

    void grow_vmm_to(size_t bytes) {
        size_t target = align_up(bytes, granularity_);
        if (target <= mapped_bytes_) return;
        if (target > va_reserved_bytes_) {
            throw std::runtime_error(
                "VmmArena::grow_vmm_to target (" + std::to_string(target) +
                ") exceeds va_reserved_bytes (" + std::to_string(va_reserved_bytes_) + ")");
        }

        ScopedCudaDevice dev_guard(device_id_);
        const auto& api = VmmDriverApi::instance();
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_id_;

        CUmemAccessDesc access{};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = device_id_;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        size_t chunk_step = align_up(std::max(granularity_, kDefaultChunkStepBytes), granularity_);
        size_t delta = target - mapped_bytes_;
        size_t expected_chunks = (delta + chunk_step - 1) / chunk_step;
        chunks_.reserve(chunks_.size() + expected_chunks);

        size_t start_chunks = chunks_.size();
        size_t cur = mapped_bytes_;

        while (cur < target) {
            size_t rem = target - cur;
            size_t sz = (rem > chunk_step) ? chunk_step : rem;
            sz = align_up(sz, granularity_);
            if (cur + sz > va_reserved_bytes_) {
                sz = va_reserved_bytes_ - cur;
            }
            if (sz == 0) {
                unwind_chunks(start_chunks);
                throw std::runtime_error("VmmArena::grow_vmm_to stalled with zero chunk size");
            }

            CUmemGenericAllocationHandle handle = 0;
            CUresult r = api.cuMemCreate(&handle, sz, &prop, 0);
            if (r != CUDA_SUCCESS) {
                unwind_chunks(start_chunks);
                throw std::runtime_error("VmmArena: cuMemCreate(" + std::to_string(sz) +
                                         " bytes, total=" + std::to_string(cur + sz) +
                                         ") failed (CUresult=" + std::to_string(static_cast<int>(r)) + ")");
            }
            r = api.cuMemMap(va_base_ + cur, sz, 0, handle, 0);
            if (r != CUDA_SUCCESS) {
                api.cuMemRelease(handle);
                unwind_chunks(start_chunks);
                throw std::runtime_error("VmmArena: cuMemMap failed (CUresult=" +
                                         std::to_string(static_cast<int>(r)) + ")");
            }
            r = api.cuMemSetAccess(va_base_ + cur, sz, &access, 1);
            if (r != CUDA_SUCCESS) {
                api.cuMemUnmap(va_base_ + cur, sz);
                api.cuMemRelease(handle);
                unwind_chunks(start_chunks);
                throw std::runtime_error("VmmArena: cuMemSetAccess failed (CUresult=" +
                                         std::to_string(static_cast<int>(r)) + ")");
            }
            chunks_.push_back(VmmChunk{handle, cur, sz});
            cur += sz;
        }
        mapped_bytes_ = cur;
        ++grow_events_;
        // NOTE: mapping_epoch_ is intentionally NOT incremented on growth because
        // va_base_ and all previously mapped [0, old_mapped_bytes_) pages are untouched!
    }

    void unwind_chunks(size_t keep_count) {
        const auto& api = VmmDriverApi::instance();
        for (size_t i = chunks_.size(); i > keep_count; --i) {
            const auto& ch = chunks_[i - 1];
            api.cuMemUnmap(va_base_ + ch.offset, ch.size);
            api.cuMemRelease(ch.handle);
        }
        chunks_.resize(keep_count);
    }

    void fallback_from_vmm(size_t bytes) {
        int saved_dev = device_id_;
        release();
        initialized_ = true;
        vmm_active_ = false;
        device_id_ = saved_dev;
        ScopedCudaDevice dev_guard(device_id_);
        cudaError_t err = cudaMalloc(&base_, bytes);
        if (err != cudaSuccess) {
            throw std::runtime_error("VmmArena fallback cudaMalloc(" + std::to_string(bytes) +
                                     ") failed: " + cudaGetErrorString(err));
        }
        mapped_bytes_ = bytes;
        offset_ = 0;
        ++grow_events_;
        ++mapping_epoch_;
    }

    bool initialized_ = false;
    bool vmm_active_ = false;
    int device_id_ = -1;
    size_t requested_va_bytes_ = 0;
    size_t granularity_ = 0;
    CUdeviceptr va_base_ = 0;
    size_t va_reserved_bytes_ = 0;
    void* base_ = nullptr;
    size_t mapped_bytes_ = 0;
    size_t offset_ = 0;
    size_t peak_used_ = 0;
    uint64_t grow_events_ = 0;
    uint64_t trim_events_ = 0;
    uint64_t mapping_epoch_ = 0;
    std::vector<VmmChunk> chunks_;
};

}  // namespace cudesign
