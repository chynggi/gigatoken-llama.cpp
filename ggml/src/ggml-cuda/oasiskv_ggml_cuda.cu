#include "oasiskv_ggml.h"
#include "oasiskv_gpu_compat.cuh"  // CUDA / ROCm-HIP headers, oasis_bf16, 32-lane warp helpers

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

namespace oasiskv {
namespace {

constexpr int32_t kMaxSparseSlots    = 2048;  // Up to 32,768 sparse tokens/head at B=16
constexpr int32_t kMaxTransferCap    = 64;    // Max C admitted blocks/head/step
constexpr int32_t kPrefillTileBlocks = 256;   // Non-UVA pinned-staging tile size (4096 tokens @ B=16)

// Exact outward-rounding Quest INT8 scale factor: (1 + 2^-20) / 127
// Paired with __fdiv_rn + __fmul_rn 1-ULP guard below so q_min * s_min <= k_min
// and q_max * s_max >= k_max strictly in IEEE-754 float32.
constexpr float kQuestInt8ScaleFactor =
    static_cast<float>((1.0 + (1.0 / 1048576.0)) / 127.0);

// 2-group head-aware bitmask helper (bit h == 1 => retrieval head, bit h == 0 => local-only head).
// Heads >= 64 default to retrieval so ~0ULL preserves 100% default behavior.
__host__ __device__ __forceinline__ bool is_retrieval_head(uint64_t mask, int32_t h) {
    return (h < 0 || h >= 64) ? true : (((mask >> static_cast<uint32_t>(h)) & 1ULL) != 0ULL);
}

inline int32_t count_retrieval_heads(uint64_t mask, int32_t h_kv) noexcept {
    int32_t cnt = 0;
    for (int32_t h = 0; h < h_kv; ++h) {
        if (is_retrieval_head(mask, h)) ++cnt;
    }
    return cnt;
}

inline void build_head_slot_maps(
    const OasisGgmlConfig& cfg,
    int32_t final_n_blks,
    int32_t new_last_blk,
    std::vector<int32_t>& slot_to_blk_ret,
    std::vector<int32_t>& slot_to_blk_loc
) {
    const int32_t W = cfg.resident_blocks();
    slot_to_blk_ret.assign(static_cast<size_t>(W), -1);
    slot_to_blk_loc.assign(static_cast<size_t>(W), -1);
    const int32_t sink = cfg.sink_blocks;
    const int32_t sparse = cfg.sparse_blocks;
    const int32_t local = cfg.local_blocks;
    const int32_t local_only = cfg.effective_local_only_blocks();
    const int32_t lstart = cfg.local_slot_start();
    const int32_t loc_lstart = W - local_only;
    const int32_t tail_slot = cfg.tail_slot();
    int32_t ring_start_blk = final_n_blks - local;
    if (ring_start_blk < sink) ring_start_blk = sink;
    int32_t loc_ring_start_blk = final_n_blks - local_only;
    if (loc_ring_start_blk < sink) loc_ring_start_blk = sink;

    const int32_t sink_end = std::min(final_n_blks, sink);
    for (int32_t b = 0; b < sink_end; ++b) {
        slot_to_blk_ret[static_cast<size_t>(b)] = b;
        slot_to_blk_loc[static_cast<size_t>(b)] = b;
    }
    if (sparse > 0 && ring_start_blk > sink) {
        int32_t sp_start = ring_start_blk - sparse;
        if (sp_start < sink) sp_start = sink;
        for (int32_t b = sp_start; b < ring_start_blk; ++b) {
            int32_t sp_slot = sink + ((b - sink) % sparse);
            slot_to_blk_ret[static_cast<size_t>(sp_slot)] = b;
        }
    }
    if (local > 1 && new_last_blk > ring_start_blk) {
        int32_t ring_cap = local - 1;
        for (int32_t b = ring_start_blk; b < new_last_blk; ++b) {
            int32_t r_slot = lstart + ((b - sink) % ring_cap);
            slot_to_blk_ret[static_cast<size_t>(r_slot)] = b;
        }
    }
    if (local_only > 1 && new_last_blk > loc_ring_start_blk) {
        int32_t ring_cap = local_only - 1;
        for (int32_t b = loc_ring_start_blk; b < new_last_blk; ++b) {
            int32_t r_slot = loc_lstart + ((b - sink) % ring_cap);
            slot_to_blk_loc[static_cast<size_t>(r_slot)] = b;
        }
    }
    if (new_last_blk >= sink) {
        slot_to_blk_ret[static_cast<size_t>(tail_slot)] = new_last_blk;
        slot_to_blk_loc[static_cast<size_t>(tail_slot)] = new_last_blk;
    }
}

// Payload for CUDA stream host callback (`cudaLaunchHostFunc`) used by the non-UVA
// async double-buffered gather ring. Owned by `NonUvaPackTracker` on the pool (never freed
// inside the callback) so CUDA error suppression cannot leak memory and destroy() reclaims all.
struct NonUvaPackArgs {
    const int32_t* plan_src;
    const int32_t* plan_dst;
    const uint8_t* plan_valid;
    const int8_t*  host_k_i8;
    const int8_t*  host_v_i8;
    const float*   host_k_scale;
    const float*   host_v_scale;
    int8_t*        dst_host_k_i8;
    int8_t*        dst_host_v_i8;
    float*         dst_host_k_scale;
    float*         dst_host_v_scale;
    int32_t*       dst_host_h;
    int32_t*       dst_host_slot;
    int32_t        n_plan_tasks;
    int32_t        n_h2d_tasks;
    int32_t        eff_cap;
    int32_t        H_kv;
    int32_t        M;
    int32_t        W;
    size_t         blk_elems;
    size_t         blk_sc_elems;
    std::atomic<bool> done{false};
};

struct NonUvaPackTracker {
    std::mutex mu;
    std::vector<std::unique_ptr<NonUvaPackArgs>> active;

    NonUvaPackArgs* add(std::unique_ptr<NonUvaPackArgs> ptr) {
        std::lock_guard<std::mutex> lock(mu);
        active.erase(
            std::remove_if(active.begin(), active.end(), [](const std::unique_ptr<NonUvaPackArgs>& p) {
                return !p || p->done.load(std::memory_order_acquire);
            }),
            active.end());
        NonUvaPackArgs* raw = ptr.get();
        active.push_back(std::move(ptr));
        return raw;
    }

    void remove_unsubmitted(NonUvaPackArgs* raw) {
        std::lock_guard<std::mutex> lock(mu);
        active.erase(
            std::remove_if(active.begin(), active.end(), [raw](const std::unique_ptr<NonUvaPackArgs>& p) {
                return p.get() == raw;
            }),
            active.end());
    }

    void clear_after_sync() {
        std::lock_guard<std::mutex> lock(mu);
        active.clear();
    }
};

static void CUDART_CB non_uva_pack_host_fn(void* user_data) {
    auto* a = static_cast<NonUvaPackArgs*>(user_data);
    int32_t n_valid = 0;
    for (int32_t t = 0; t < a->n_plan_tasks && n_valid < a->n_h2d_tasks; ++t) {
        if (!a->plan_valid[t]) continue;
        const int32_t h = t / a->eff_cap;
        const int32_t src_b = a->plan_src[t];
        const int32_t dst_s = a->plan_dst[t];
        if (h < 0 || h >= a->H_kv || src_b < 0 || src_b >= a->M || dst_s < 0 || dst_s >= a->W) {
            continue;
        }
        const size_t src_blk_idx = static_cast<size_t>(h) * static_cast<size_t>(a->M) + static_cast<size_t>(src_b);
        const size_t dst_idx = static_cast<size_t>(n_valid);
        std::memcpy(a->dst_host_k_i8 + dst_idx * a->blk_elems,
                    a->host_k_i8 + src_blk_idx * a->blk_elems,
                    a->blk_elems * sizeof(int8_t));
        std::memcpy(a->dst_host_v_i8 + dst_idx * a->blk_elems,
                    a->host_v_i8 + src_blk_idx * a->blk_elems,
                    a->blk_elems * sizeof(int8_t));
        std::memcpy(a->dst_host_k_scale + dst_idx * a->blk_sc_elems,
                    a->host_k_scale + src_blk_idx * a->blk_sc_elems,
                    a->blk_sc_elems * sizeof(float));
        std::memcpy(a->dst_host_v_scale + dst_idx * a->blk_sc_elems,
                    a->host_v_scale + src_blk_idx * a->blk_sc_elems,
                    a->blk_sc_elems * sizeof(float));
        a->dst_host_h[dst_idx] = h;
        a->dst_host_slot[dst_idx] = dst_s;
        ++n_valid;
    }
    for (int32_t t = n_valid; t < a->n_h2d_tasks; ++t) {
        a->dst_host_h[t] = -1;
        a->dst_host_slot[t] = -1;
    }
    a->done.store(true, std::memory_order_release);
}

// ----------------------------------------------------------------------------
// Multi-GPU RAII Device Affinity Guard
// ----------------------------------------------------------------------------
struct ScopedCudaDevice {
    int prev_device = -1;
    bool switched = false;
    cudaError_t err = cudaSuccess;

    explicit ScopedCudaDevice(int target_device) {
        if (target_device < 0) return;
        err = cudaGetDevice(&prev_device);
        if (err != cudaSuccess) return;
        if (prev_device != target_device) {
            err = cudaSetDevice(target_device);
            if (err == cudaSuccess) switched = true;
        }
    }

    ~ScopedCudaDevice() {
        if (switched && prev_device >= 0) {
            (void) cudaSetDevice(prev_device);
        }
    }

    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
};

// ----------------------------------------------------------------------------
// Device Type Conversion Helpers (UB-free via memcpy, SM >= 70 compatible)
// ----------------------------------------------------------------------------

template <typename T>
__device__ __forceinline__ float to_f32(T x);

template <>
__device__ __forceinline__ float to_f32<__half>(__half x) {
    return __half2float(x);
}

template <>
__device__ __forceinline__ float to_f32<oasis_bf16>(oasis_bf16 x) {
    return __bfloat162float(x);
}

template <>
__device__ __forceinline__ float to_f32<float>(float x) {
    return x;
}

template <typename T>
__device__ __forceinline__ T from_f32(float x);

template <>
__device__ __forceinline__ __half from_f32<__half>(float x) {
    return __float2half(x);
}

template <>
__device__ __forceinline__ oasis_bf16 from_f32<oasis_bf16>(float x) {
    return __float2bfloat16(x);
}

template <typename HOT_T, typename IN_T>
__device__ __forceinline__ HOT_T convert_elem(IN_T x) {
    if constexpr (std::is_same_v<HOT_T, IN_T>) {
        return x;
    } else {
        return from_f32<HOT_T>(to_f32<IN_T>(x));
    }
}

inline bool is_supported_sphere_dim(int32_t D) noexcept {
    return D == 64 || D == 128 || D == 192 || D == 256 || D == 320 || D == 512;
}

// ----------------------------------------------------------------------------
// SphereIndex INT4 WHT Device Helpers (verified 1:1 with sphere_index_cuda.py)
// ----------------------------------------------------------------------------

template <typename T>
__device__ __forceinline__ float2 load_pair_f32(const T* ptr) {
    return make_float2(to_f32(ptr[0]), to_f32(ptr[1]));
}

template <>
__device__ __forceinline__ float2 load_pair_f32<__half>(const __half* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        __half2 h2 = *reinterpret_cast<const __half2*>(ptr);
        return __half22float2(h2);
    }
    return make_float2(__half2float(ptr[0]), __half2float(ptr[1]));
}

template <>
__device__ __forceinline__ float2 load_pair_f32<oasis_bf16>(const oasis_bf16* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        oasis_bf162 b2 = *reinterpret_cast<const oasis_bf162*>(ptr);
        return __bfloat1622float2(b2);
    }
    return make_float2(__bfloat162float(ptr[0]), __bfloat162float(ptr[1]));
}

template <>
__device__ __forceinline__ float2 load_pair_f32<float>(const float* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
        return *reinterpret_cast<const float2*>(ptr);
    }
    return make_float2(ptr[0], ptr[1]);
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += oasis_shfl_down_32(v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max_all_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = oasis_shfl_xor_32(v, offset);
        if (isnan(other) || other > v) v = other;
    }
    return v;
}

// In-register orthonormal Walsh-Hadamard Transform across a 32-thread warp (zero shared memory).
// Power-of-2 D in {64, 128, 256, 512}: full-D WHT (1 / sqrt(D)).
// Non-power-of-2 D in {192, 320}: 64-element block-diagonal WHT (1 / 8).
template <int D_CONST>
__device__ __forceinline__ void warp_wht_inplace(float* v, int lane) {
    constexpr int C = D_CONST / 64;

    // Stage 0 (bit 0, h = 1): intra-register pair butterfly
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        float a = v[2 * c];
        float b = v[2 * c + 1];
        v[2 * c]     = a + b;
        v[2 * c + 1] = a - b;
    }

    // Stages 1..5 (bits 1..5, h = 2, 4, 8, 16, 32): warp-shuffle butterflies
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 2 * C; ++i) {
            float x = v[i];
            float other = oasis_shfl_xor_32(x, mask);
            v[i] = hi ? (other - x) : (x + other);
        }
    }

    // Cross-chunk stages for power-of-2 D > 64 (purely in registers)
    if constexpr (D_CONST == 128) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float a = v[r];
            float b = v[2 + r];
            v[r]     = a + b;
            v[2 + r] = a - b;
        }
    } else if constexpr (D_CONST == 256) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float a0 = v[0 + r];
            float b0 = v[2 + r];
            v[0 + r] = a0 + b0;
            v[2 + r] = a0 - b0;

            float a1 = v[4 + r];
            float b1 = v[6 + r];
            v[4 + r] = a1 + b1;
            v[6 + r] = a1 - b1;
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float a = v[r];
            float b = v[4 + r];
            v[r]     = a + b;
            v[4 + r] = a - b;
        }
    } else if constexpr (D_CONST == 512) {
        // Stage 6 (bit 6, chunk stride 1: c ^ 1 -> pairs (0,1), (2,3), (4,5), (6,7))
        #pragma unroll
        for (int base = 0; base < 16; base += 4) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                float a = v[base + r];
                float b = v[base + 2 + r];
                v[base + r]     = a + b;
                v[base + 2 + r] = a - b;
            }
        }
        // Stage 7 (bit 7, chunk stride 2: c ^ 2 -> pairs (0,2), (1,3), (4,6), (5,7))
        #pragma unroll
        for (int base = 0; base < 16; base += 8) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float a = v[base + r];
                float b = v[base + 4 + r];
                v[base + r]     = a + b;
                v[base + 4 + r] = a - b;
            }
        }
        // Stage 8 (bit 8, chunk stride 4: c ^ 4 -> pairs (0,4), (1,5), (2,6), (3,7))
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float a = v[r];
            float b = v[8 + r];
            v[r]     = a + b;
            v[8 + r] = a - b;
        }
    }

    constexpr float inv_sqrt =
        (D_CONST == 512) ? 0.04419417382415922f :
        (D_CONST == 256) ? 0.0625f :
        (D_CONST == 128) ? 0.08838834764831845f :
                           0.125f;
    #pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        v[i] *= inv_sqrt;
    }
}

// Warp-level sealing of one (B, D) key block (with arbitrary token stride for HND/NHD)
// into packed INT4 (D/2 uint8) + FP32 scale + FP16 (r_rope, r_nope) radii.
template <typename T, int D_CONST>
__device__ __forceinline__ void sphere_seal_one_block_strided_warp(
    const T* __restrict__ k_blk,       // token t at k_blk + t * tok_stride, contiguous in d
    int64_t tok_stride,
    const float* __restrict__ signs,   // [D]
    int32_t B,
    int32_t rope_dim,
    uint8_t* __restrict__ dst_packed,  // [D/2]
    float* __restrict__ dst_scale,     // [1]
    __half* __restrict__ dst_radii,    // [2]
    int lane
) {
    constexpr int C = D_CONST / 64;
    float mu[2 * C];
    #pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        mu[i] = 0.0f;
    }

    // Pass 1: centroid mu = mean_{t=0..B-1} K[t] in FP32
    for (int32_t t = 0; t < B; ++t) {
        const T* k_row = k_blk + static_cast<int64_t>(t) * tok_stride;
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            int d0 = c * 64 + 2 * lane;
            float2 p = load_pair_f32<T>(k_row + d0);
            mu[2 * c]     += p.x;
            mu[2 * c + 1] += p.y;
        }
    }

    const float inv_B = 1.0f / static_cast<float>(B);
    #pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        mu[i] *= inv_B;
    }

    // Pass 2: Euclidean radii r_rope, r_nope = max_t ||K[t] - mu||_2 (0 when B == 1)
    float max_sq_rope = 0.0f;
    float max_sq_nope = 0.0f;
    if (B > 1) {
        for (int32_t t = 0; t < B; ++t) {
            const T* k_row = k_blk + static_cast<int64_t>(t) * tok_stride;
            float sq_rope = 0.0f;
            float sq_nope = 0.0f;
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * lane;
                float2 p = load_pair_f32<T>(k_row + d0);
                float df0 = p.x - mu[2 * c];
                float df1 = p.y - mu[2 * c + 1];
                if (d0 < rope_dim) {
                    sq_rope = fmaf(df0, df0, sq_rope);
                } else {
                    sq_nope = fmaf(df0, df0, sq_nope);
                }
                if (d0 + 1 < rope_dim) {
                    sq_rope = fmaf(df1, df1, sq_rope);
                } else {
                    sq_nope = fmaf(df1, df1, sq_nope);
                }
            }
            sq_rope = warp_sum_f32(sq_rope);
            sq_nope = warp_sum_f32(sq_nope);
            if (lane == 0) {
                if (isnan(sq_rope) || sq_rope > max_sq_rope) max_sq_rope = sq_rope;
                if (isnan(sq_nope) || sq_nope > max_sq_nope) max_sq_nope = sq_nope;
            }
        }
    }
    if (lane == 0) {
        float r_rope = fminf(fmaxf(sqrtf(max_sq_rope), 0.0f), 65504.0f);
        float r_nope = fminf(fmaxf(sqrtf(max_sq_nope), 0.0f), 65504.0f);
        dst_radii[0] = __float2half(r_rope);
        dst_radii[1] = __float2half(r_nope);
    }

    // Pass 3: randomized WHT on mu + symmetric INT4 packing
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * lane;
        float2 s = load_pair_f32<float>(signs + d0);
        mu[2 * c]     *= s.x;
        mu[2 * c + 1] *= s.y;
    }

    warp_wht_inplace<D_CONST>(mu, lane);

    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        float a = fabsf(mu[i]);
        if (isnan(a) || a > local_max) local_max = a;
    }
    float max_abs = warp_max_all_f32(local_max);
    float scale = fmaxf(max_abs / 7.0f, 1e-30f);
    if (lane == 0) {
        *dst_scale = scale;
    }

    #pragma unroll
    for (int c = 0; c < C; ++c) {
        float f0 = fminf(fmaxf(rintf(mu[2 * c] / scale), -7.0f), 7.0f);
        float f1 = fminf(fmaxf(rintf(mu[2 * c + 1] / scale), -7.0f), 7.0f);
        int q0 = static_cast<int>(f0);
        int q1 = static_cast<int>(f1);
        uint8_t packed_byte = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
        dst_packed[c * 32 + lane] = packed_byte;
    }
}

__device__ __forceinline__ void unpack_u32_to_8f(uint32_t w, float* dst) {
    dst[0] = static_cast<float>(static_cast<int>((w      ) & 0xFu) - 8);
    dst[1] = static_cast<float>(static_cast<int>((w >>  4) & 0xFu) - 8);
    dst[2] = static_cast<float>(static_cast<int>((w >>  8) & 0xFu) - 8);
    dst[3] = static_cast<float>(static_cast<int>((w >> 12) & 0xFu) - 8);
    dst[4] = static_cast<float>(static_cast<int>((w >> 16) & 0xFu) - 8);
    dst[5] = static_cast<float>(static_cast<int>((w >> 20) & 0xFu) - 8);
    dst[6] = static_cast<float>(static_cast<int>((w >> 24) & 0xFu) - 8);
    dst[7] = static_cast<float>(static_cast<int>((w >> 28) & 0xFu) - 8);
}

// Tiny device-scalar setters & fused q_staging copy + step increment (stream-ordered, zero host sync)
__global__ void set_i32_scalar_kernel(int32_t* __restrict__ dst, int32_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *dst = val;
}

__global__ void set_i64_scalar_kernel(int64_t* __restrict__ dst, int64_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *dst = val;
}

template <typename Q_T>
__global__ void stage_q_and_inc_step_kernel(
    Q_T* __restrict__ dst_q,
    const Q_T* __restrict__ src_q,
    int32_t n_elems,
    int64_t* __restrict__ d_step
) {
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < n_elems; i += static_cast<int32_t>(blockDim.x)) {
        dst_q[i] = src_q[i];
    }
    if (threadIdx.x == 0 && d_step != nullptr) {
        *d_step = (*d_step) + 1;
    }
}

// Valid score predicate for Radix Top-K: retains +INFINITY (ranks highest for BF16/F16 overflow),
// excludes NaN and -INFINITY (ineligible / masked blocks).
__device__ __forceinline__ bool is_valid_quest_score(float sc) {
    return !isnan(sc) && (sc != -INFINITY);
}

// Effective block score with optional 1-hop successor (`b + 1`) co-fetch.
// Reads immutable `score_row[b - 1]` so propagation never smears past 1 hop and never
// promotes an ineligible (`-INFINITY` or `NaN`) block into a valid score.
__device__ __forceinline__ float read_effective_quest_score(
    const float* __restrict__ score_row,
    int32_t b,
    int32_t elig_start,
    bool successor_cofetch
) {
    float sc = score_row[b];
    if (!successor_cofetch || b <= elig_start || !is_valid_quest_score(sc)) {
        return sc;
    }
    float prev = score_row[b - 1];
    if (isfinite(prev)) {
        float prop = nextafterf(prev, -INFINITY);
        if (prop > sc) sc = prop;
    }
    return sc;
}

// IEEE-754 float -> order-preserving uint32_t (larger float => larger uint32_t).
// Canonicalizes -0.0f to +0.0f so zero has a single key. +INFINITY maps to 0xff800000u (> FLT_MAX).
__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    if (f == 0.0f) f = 0.0f;
    uint32_t bits = 0u;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t mask = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return bits ^ mask;
}

__device__ __forceinline__ bool topk_comes_before(
    uint32_t u_a, int32_t blk_a,
    uint32_t u_b, int32_t blk_b
) {
    if (blk_a < 0) return false;
    if (blk_b < 0) return true;
    return (u_a > u_b) || (u_a == u_b && blk_a < blk_b);
}

// ----------------------------------------------------------------------------
// In-Place Page-Table Bijection Rebind (Single KV Head)
// ----------------------------------------------------------------------------
__device__ __forceinline__ void rebind_slot_one_head(
    int32_t* __restrict__ g2c,
    int32_t* __restrict__ c2g,
    int32_t W,
    int32_t M,
    int32_t slot,
    int32_t new_blk
) {
    if (slot < 0 || slot >= W) return;
    int32_t old_cpu = g2c[slot];
    if (old_cpu >= 0 && old_cpu < M && c2g[old_cpu] == slot) {
        c2g[old_cpu] = -1;
    }
    if (new_blk >= 0 && new_blk < M) {
        int32_t prev_slot = c2g[new_blk];
        if (prev_slot >= 0 && prev_slot < W && prev_slot != slot) {
            g2c[prev_slot] = -1;
        }
        c2g[new_blk] = slot;
    }
    g2c[slot] = new_blk;
}

// ----------------------------------------------------------------------------
// Strict Outward-Rounding INT8 Quest Index Sealer (warp 0 min, warp 1 max)
// ----------------------------------------------------------------------------
__device__ __forceinline__ void seal_int8_index_one_head(
    const float* __restrict__ tail_k_min,  // [D]
    const float* __restrict__ tail_k_max,  // [D]
    int8_t* __restrict__ idx_k_min,        // [D]
    int8_t* __restrict__ idx_k_max,        // [D]
    float* __restrict__ idx_k_min_scale,   // scalar
    float* __restrict__ idx_k_max_scale,   // scalar
    int32_t D,
    int warp_id,
    int lane
) {
    if (warp_id == 0) {
        float mx = 0.0f;
        for (int32_t d = lane; d < D; d += 32) {
            float a = fabsf(tail_k_min[d]);
            if (a > mx) mx = a;
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float o = oasis_shfl_xor_32(mx, offset);
            if (o > mx) mx = o;
        }
        float scale = fmaxf(mx * kQuestInt8ScaleFactor, 1e-30f);
        if (lane == 0) *idx_k_min_scale = scale;
        for (int32_t d = lane; d < D; d += 32) {
            float x = tail_k_min[d];
            float q = fminf(fmaxf(floorf(__fdiv_rn(x, scale)), -127.0f), 127.0f);
            // 1-ULP guard guarantees __fmul_rn(q, scale) <= x strictly
            if (__fmul_rn(q, scale) > x && q > -127.0f) q -= 1.0f;
            idx_k_min[d] = static_cast<int8_t>(q);
        }
    } else if (warp_id == 1) {
        float mx = 0.0f;
        for (int32_t d = lane; d < D; d += 32) {
            float a = fabsf(tail_k_max[d]);
            if (a > mx) mx = a;
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float o = oasis_shfl_xor_32(mx, offset);
            if (o > mx) mx = o;
        }
        float scale = fmaxf(mx * kQuestInt8ScaleFactor, 1e-30f);
        if (lane == 0) *idx_k_max_scale = scale;
        for (int32_t d = lane; d < D; d += 32) {
            float x = tail_k_max[d];
            float q = fminf(fmaxf(ceilf(__fdiv_rn(x, scale)), -127.0f), 127.0f);
            // 1-ULP guard guarantees __fmul_rn(q, scale) >= x strictly
            if (__fmul_rn(q, scale) < x && q < 127.0f) q += 1.0f;
            idx_k_max[d] = static_cast<int8_t>(q);
        }
    }
}

// ----------------------------------------------------------------------------
// Per-Token Symmetric INT8 Quantization Helper (1 warp handles 1 token of length D)
// ----------------------------------------------------------------------------
template <typename IN_T>
__device__ __forceinline__ void quantize_token_to_int8_warp(
    const IN_T* __restrict__ tk,
    const IN_T* __restrict__ tv,
    int8_t* __restrict__ dtk,
    int8_t* __restrict__ dtv,
    float* __restrict__ out_sk,
    float* __restrict__ out_sv,
    int32_t D,
    int lane
) {
    float mk = 0.0f;
    float mv = 0.0f;
    for (int32_t d = lane; d < D; d += 32) {
        float fk = fabsf(to_f32(tk[d]));
        float fv = fabsf(to_f32(tv[d]));
        if (fk > mk) mk = fk;
        if (fv > mv) mv = fv;
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ok = oasis_shfl_xor_32(mk, offset);
        float ov = oasis_shfl_xor_32(mv, offset);
        if (ok > mk) mk = ok;
        if (ov > mv) mv = ov;
    }
    float sk = fmaxf(__fdiv_rn(mk, 127.0f), 1e-7f);
    float sv = fmaxf(__fdiv_rn(mv, 127.0f), 1e-7f);
    float inv_sk = __fdiv_rn(1.0f, sk);
    float inv_sv = __fdiv_rn(1.0f, sv);
    if (lane == 0) {
        *out_sk = sk;
        *out_sv = sv;
    }
    if ((D & 3) == 0 &&
        (((reinterpret_cast<uintptr_t>(dtk) | reinterpret_cast<uintptr_t>(dtv)) & 3u) == 0u)) {
        int32_t vecs = D >> 2;
        uint32_t* dk4 = reinterpret_cast<uint32_t*>(dtk);
        uint32_t* dv4 = reinterpret_cast<uint32_t*>(dtv);
        for (int32_t v = lane; v < vecs; v += 32) {
            int32_t base = v << 2;
            int8_t ck[4];
            ck[0] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tk[base + 0]) * inv_sk), -127.0f), 127.0f));
            ck[1] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tk[base + 1]) * inv_sk), -127.0f), 127.0f));
            ck[2] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tk[base + 2]) * inv_sk), -127.0f), 127.0f));
            ck[3] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tk[base + 3]) * inv_sk), -127.0f), 127.0f));
            uint32_t pk = 0u;
            memcpy(&pk, ck, sizeof(pk));
            dk4[v] = pk;

            int8_t cv[4];
            cv[0] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tv[base + 0]) * inv_sv), -127.0f), 127.0f));
            cv[1] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tv[base + 1]) * inv_sv), -127.0f), 127.0f));
            cv[2] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tv[base + 2]) * inv_sv), -127.0f), 127.0f));
            cv[3] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tv[base + 3]) * inv_sv), -127.0f), 127.0f));
            uint32_t pv = 0u;
            memcpy(&pv, cv, sizeof(pv));
            dv4[v] = pv;
        }
    } else {
        for (int32_t d = lane; d < D; d += 32) {
            dtk[d] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tk[d]) * inv_sk), -127.0f), 127.0f));
            dtv[d] = static_cast<int8_t>(fminf(fmaxf(rintf(to_f32(tv[d]) * inv_sv), -127.0f), 127.0f));
        }
    }
}

// ----------------------------------------------------------------------------
// Per-Token Randomized WHT + Symmetric INT4 Quantization / Dequantization
// (Zero shared memory, 1 warp handles 1 token of length D_CONST in {64,128,192,256,320})
// ----------------------------------------------------------------------------
template <typename IN_T, int D_CONST>
__device__ __forceinline__ void quantize_vec_wht_int4_warp(
    const IN_T* __restrict__ src,
    const float* __restrict__ signs,
    uint8_t* __restrict__ dst_packed,
    float* __restrict__ out_scale,
    int lane
) {
    constexpr int C = D_CONST / 64;
    float v[2 * C];
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * lane;
        float2 p = load_pair_f32<IN_T>(src + d0);
        float2 s = load_pair_f32<float>(signs + d0);
        v[2 * c]     = p.x * s.x;
        v[2 * c + 1] = p.y * s.y;
    }

    warp_wht_inplace<D_CONST>(v, lane);

    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2 * C; ++i) {
        float a = fabsf(v[i]);
        if (isnan(a) || a > local_max) local_max = a;
    }
    float max_abs = warp_max_all_f32(local_max);
    float scale = fmaxf(max_abs / 7.0f, 1e-30f);
    if (lane == 0) {
        *out_scale = scale;
    }

    #pragma unroll
    for (int c = 0; c < C; ++c) {
        float f0 = fminf(fmaxf(rintf(v[2 * c] / scale), -7.0f), 7.0f);
        float f1 = fminf(fmaxf(rintf(v[2 * c + 1] / scale), -7.0f), 7.0f);
        int q0 = static_cast<int>(f0);
        int q1 = static_cast<int>(f1);
        dst_packed[c * 32 + lane] = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
    }
}

template <typename IN_T, int D_CONST>
__device__ __forceinline__ void quantize_token_to_wht_int4_warp(
    const IN_T* __restrict__ tk,
    const IN_T* __restrict__ tv,
    const float* __restrict__ signs,
    uint8_t* __restrict__ dtk,
    uint8_t* __restrict__ dtv,
    float* __restrict__ out_sk,
    float* __restrict__ out_sv,
    int lane
) {
    quantize_vec_wht_int4_warp<IN_T, D_CONST>(tk, signs, dtk, out_sk, lane);
    quantize_vec_wht_int4_warp<IN_T, D_CONST>(tv, signs, dtv, out_sv, lane);
}

template <typename OUT_T, int D_CONST>
__device__ __forceinline__ void dequantize_vec_wht_int4_warp(
    const uint8_t* __restrict__ src_packed,
    float scale,
    const float* __restrict__ signs,
    OUT_T* __restrict__ dst,
    int lane
) {
    constexpr int C = D_CONST / 64;
    float v[2 * C];
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        uint8_t b = src_packed[c * 32 + lane];
        int q0 = static_cast<int>(b & 0xFu) - 8;
        int q1 = static_cast<int>((b >> 4) & 0xFu) - 8;
        v[2 * c]     = static_cast<float>(q0) * scale;
        v[2 * c + 1] = static_cast<float>(q1) * scale;
    }

    warp_wht_inplace<D_CONST>(v, lane);

    #pragma unroll
    for (int c = 0; c < C; ++c) {
        int d0 = c * 64 + 2 * lane;
        float2 s = load_pair_f32<float>(signs + d0);
        dst[d0]     = from_f32<OUT_T>(v[2 * c] * s.x);
        dst[d0 + 1] = from_f32<OUT_T>(v[2 * c + 1] * s.y);
    }
}

template <typename OUT_T, int D_CONST>
__device__ __forceinline__ void dequantize_token_from_wht_int4_warp(
    const uint8_t* __restrict__ stk,
    const uint8_t* __restrict__ stv,
    float sk,
    float sv,
    const float* __restrict__ signs,
    OUT_T* __restrict__ dtk,
    OUT_T* __restrict__ dtv,
    int lane
) {
    dequantize_vec_wht_int4_warp<OUT_T, D_CONST>(stk, sk, signs, dtk, lane);
    dequantize_vec_wht_int4_warp<OUT_T, D_CONST>(stv, sv, signs, dtv, lane);
}

// ----------------------------------------------------------------------------
// 1. Bank-Conflict-Free Shrunk-Box Quest Scorer (Fast Path: D in {128, 256})
// ----------------------------------------------------------------------------
// Grid: ((M + 31) / 32, H_kv), Block: 256 (8 warps, 4 blocks/warp = 32 blocks/CTA)
// Supports Q_T in {__half, oasis_bf16, float}.
template <typename Q_T, int D_CONST>
__global__ OASIS_LAUNCH_BOUNDS(256, 4) void quest_score_int8_fast_kernel(
    const Q_T* __restrict__ q,              // [H_q, D]
    const int8_t* __restrict__ k_min,       // [H_kv, M, D]
    const int8_t* __restrict__ k_max,       // [H_kv, M, D]
    const float* __restrict__ k_min_scale,  // [H_kv, M]
    const float* __restrict__ k_max_scale,  // [H_kv, M]
    float* __restrict__ scores_out,         // [H_kv, M]
    int32_t H_q,
    int32_t H_kv,
    int32_t M,
    int32_t B,
    int32_t local_blocks,
    int32_t elig_start,
    int32_t elig_end,
    const int32_t* __restrict__ d_seq_len_ptr,
    float quest_alpha,
    int32_t gqa_reduce_mode,                // 0 = max, 1 = mean
    uint64_t retrieval_head_mask
) {
    constexpr int kNumWarps      = 8;
    constexpr int kBlocksPerWarp = 4;
    constexpr int kBlocksPerCta  = kNumWarps * kBlocksPerWarp;
    constexpr int kKW            = D_CONST / 32;  // 8 for D=256, 4 for D=128
    constexpr int kSmemHalf      = 2048;

    int32_t h = static_cast<int32_t>(blockIdx.y);
    int32_t tile_start = static_cast<int32_t>(blockIdx.x) * kBlocksPerCta;
    if (h >= H_kv || tile_start >= M) return;
    int32_t tile_end = tile_start + kBlocksPerCta;
    if (tile_end > M) tile_end = M;

    int tid = threadIdx.x;
    float* out_row = scores_out + static_cast<int64_t>(h) * M;
    if (!is_retrieval_head(retrieval_head_mask, h)) {
        for (int32_t b = tile_start + tid; b < tile_end; b += 256) {
            out_row[b] = -INFINITY;
        }
        return;
    }

    if (d_seq_len_ptr != nullptr) {
        int32_t sl = *d_seq_len_ptr;
        int32_t nb = (sl > 0) ? ((sl + B - 1) / B) : 0;
        elig_end = nb - local_blocks;
        if (elig_end < 0) elig_end = 0;
        if (elig_end > M) elig_end = M;
    }

    if (tile_start >= elig_end || tile_end <= elig_start) {
        for (int32_t b = tile_start + tid; b < tile_end; b += 256) {
            out_row[b] = -INFINITY;
        }
        return;
    }

    __shared__ __align__(16) float smem_q_hi[kSmemHalf];
    __shared__ __align__(16) float smem_q_lo[kSmemHalf];

    int32_t G = H_q / H_kv;
    float c_hi = 0.5f * (1.0f + quest_alpha);
    float c_lo = 0.5f * (1.0f - quest_alpha);
    const Q_T* q_base = q + static_cast<int64_t>(h) * G * D_CONST;

    int32_t q_elems = G * D_CONST;
    for (int32_t idx = tid; idx < q_elems; idx += 256) {
        int32_t g = idx / D_CONST;
        int32_t d = idx - g * D_CONST;
        int32_t l = d / kKW;
        int32_t k = d - l * kKW;
        float qf = to_f32(q_base[idx]);
        float qp = isnan(qf) ? qf : ((qf > 0.0f) ? qf : 0.0f);
        float qn = isnan(qf) ? qf : ((qf < 0.0f) ? qf : 0.0f);
        int32_t smem_idx = (g * kKW + k) * 32 + l;
        smem_q_hi[smem_idx] = c_hi * qp + c_lo * qn;
        smem_q_lo[smem_idx] = c_hi * qn + c_lo * qp;
    }
    __syncthreads();

    int warp_id = tid >> 5;
    int lane = tid & 31;
    const int8_t* kmin_base = k_min + static_cast<int64_t>(h) * M * D_CONST;
    const int8_t* kmax_base = k_max + static_cast<int64_t>(h) * M * D_CONST;
    const float* smin_base = k_min_scale + static_cast<int64_t>(h) * M;
    const float* smax_base = k_max_scale + static_cast<int64_t>(h) * M;
    float inv_g = 1.0f / static_cast<float>(G);

    #pragma unroll 1
    for (int it = 0; it < kBlocksPerWarp; ++it) {
        int32_t b = tile_start + it * kNumWarps + warp_id;
        if (b >= tile_end) continue;
        if (b < elig_start || b >= elig_end) {
            if (lane == 0) out_row[b] = -INFINITY;
            continue;
        }

        const int8_t* kmn = kmin_base + static_cast<int64_t>(b) * D_CONST;
        const int8_t* kmx = kmax_base + static_cast<int64_t>(b) * D_CONST;
        float s_min = smin_base[b];
        float s_max = smax_base[b];
        float fn[kKW];
        float fx[kKW];

        if constexpr (D_CONST == 256) {
            uint2 vn = reinterpret_cast<const uint2*>(kmn)[lane];
            uint2 vx = reinterpret_cast<const uint2*>(kmx)[lane];
            int8_t cn[8];
            int8_t cx[8];
            memcpy(cn, &vn, sizeof(cn));
            memcpy(cx, &vx, sizeof(cx));
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                fn[k] = static_cast<float>(cn[k]) * s_min;
                fx[k] = static_cast<float>(cx[k]) * s_max;
            }
        } else {
            uint32_t vn = reinterpret_cast<const uint32_t*>(kmn)[lane];
            uint32_t vx = reinterpret_cast<const uint32_t*>(kmx)[lane];
            int8_t cn[4];
            int8_t cx[4];
            memcpy(cn, &vn, sizeof(cn));
            memcpy(cx, &vx, sizeof(cx));
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                fn[k] = static_cast<float>(cn[k]) * s_min;
                fx[k] = static_cast<float>(cx[k]) * s_max;
            }
        }

        float best = (gqa_reduce_mode == 0) ? -INFINITY : 0.0f;
        for (int32_t g = 0; g < G; ++g) {
            float acc = 0.0f;
            int32_t base_s = g * kKW * 32 + lane;
            #pragma unroll
            for (int k = 0; k < kKW; ++k) {
                acc = fmaf(smem_q_hi[base_s + k * 32], fx[k], acc);
                acc = fmaf(smem_q_lo[base_s + k * 32], fn[k], acc);
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                acc += oasis_shfl_down_32(acc, offset);
            }
            if (lane == 0) {
                if (gqa_reduce_mode == 0) {
                    if (g == 0 || isnan(acc) || acc > best) best = acc;
                } else {
                    best += acc;
                }
            }
        }
        if (lane == 0) {
            out_row[b] = (gqa_reduce_mode == 0) ? best : (best * inv_g);
        }
    }
}

// ----------------------------------------------------------------------------
// 1b. General Fallback Shrunk-Box Quest Scorer (arbitrary D <= 2048, arbitrary G)
// ----------------------------------------------------------------------------
template <typename Q_T>
__global__ void quest_score_int8_general_kernel(
    const Q_T* __restrict__ q,              // [H_q, D]
    const int8_t* __restrict__ k_min,       // [H_kv, M, D]
    const int8_t* __restrict__ k_max,       // [H_kv, M, D]
    const float* __restrict__ k_min_scale,  // [H_kv, M]
    const float* __restrict__ k_max_scale,  // [H_kv, M]
    float* __restrict__ scores_out,         // [H_kv, M]
    int32_t H_q,
    int32_t H_kv,
    int32_t M,
    int32_t B,
    int32_t local_blocks,
    int32_t D,
    int32_t elig_start,
    int32_t elig_end,
    const int32_t* __restrict__ d_seq_len_ptr,
    float quest_alpha,
    int32_t gqa_reduce_mode,
    uint64_t retrieval_head_mask
) {
    constexpr int kNumWarps      = 8;
    constexpr int kBlocksPerWarp = 4;
    constexpr int kBlocksPerCta  = kNumWarps * kBlocksPerWarp;
    constexpr int kSmemHalf      = 2048;

    int32_t h = static_cast<int32_t>(blockIdx.y);
    int32_t tile_start = static_cast<int32_t>(blockIdx.x) * kBlocksPerCta;
    if (h >= H_kv || tile_start >= M) return;
    int32_t tile_end = tile_start + kBlocksPerCta;
    if (tile_end > M) tile_end = M;

    int tid = threadIdx.x;
    float* out_row = scores_out + static_cast<int64_t>(h) * M;
    if (!is_retrieval_head(retrieval_head_mask, h)) {
        for (int32_t b = tile_start + tid; b < tile_end; b += 256) {
            out_row[b] = -INFINITY;
        }
        return;
    }

    if (d_seq_len_ptr != nullptr) {
        int32_t sl = *d_seq_len_ptr;
        int32_t nb = (sl > 0) ? ((sl + B - 1) / B) : 0;
        elig_end = nb - local_blocks;
        if (elig_end < 0) elig_end = 0;
        if (elig_end > M) elig_end = M;
    }

    if (tile_start >= elig_end || tile_end <= elig_start) {
        for (int32_t b = tile_start + tid; b < tile_end; b += 256) {
            out_row[b] = -INFINITY;
        }
        return;
    }

    __shared__ __align__(16) float smem_q_hi[kSmemHalf];
    __shared__ __align__(16) float smem_q_lo[kSmemHalf];

    int32_t G = H_q / H_kv;
    int32_t g_chunk_max = kSmemHalf / D;
    if (g_chunk_max > 8) g_chunk_max = 8;
    if (g_chunk_max < 1) g_chunk_max = 1;

    float c_hi = 0.5f * (1.0f + quest_alpha);
    float c_lo = 0.5f * (1.0f - quest_alpha);
    int warp_id = tid >> 5;
    int lane = tid & 31;

    const int8_t* kmin_base = k_min + static_cast<int64_t>(h) * M * D;
    const int8_t* kmax_base = k_max + static_cast<int64_t>(h) * M * D;
    const float* smin_base = k_min_scale + static_cast<int64_t>(h) * M;
    const float* smax_base = k_max_scale + static_cast<int64_t>(h) * M;
    const Q_T* q_base = q + static_cast<int64_t>(h) * G * D;

    float out_val[kBlocksPerWarp];
    #pragma unroll
    for (int it = 0; it < kBlocksPerWarp; ++it) {
        out_val[it] = (gqa_reduce_mode == 0) ? -INFINITY : 0.0f;
    }

    for (int32_t g0 = 0; g0 < G; g0 += g_chunk_max) {
        int32_t g_cnt = G - g0;
        if (g_cnt > g_chunk_max) g_cnt = g_chunk_max;
        int32_t q_elems = g_cnt * D;
        for (int32_t idx = tid; idx < q_elems; idx += 256) {
            float qf = to_f32(q_base[static_cast<int64_t>(g0) * D + idx]);
            float qp = isnan(qf) ? qf : ((qf > 0.0f) ? qf : 0.0f);
            float qn = isnan(qf) ? qf : ((qf < 0.0f) ? qf : 0.0f);
            smem_q_hi[idx] = c_hi * qp + c_lo * qn;
            smem_q_lo[idx] = c_hi * qn + c_lo * qp;
        }
        __syncthreads();

        #pragma unroll
        for (int it = 0; it < kBlocksPerWarp; ++it) {
            int32_t b = tile_start + it * kNumWarps + warp_id;
            if (b >= elig_start && b < elig_end) {
                const int8_t* kmn = kmin_base + static_cast<int64_t>(b) * D;
                const int8_t* kmx = kmax_base + static_cast<int64_t>(b) * D;
                float s_min = smin_base[b];
                float s_max = smax_base[b];
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int32_t d = lane; d < D; d += 32) {
                    float fn = static_cast<float>(kmn[d]) * s_min;
                    float fx = static_cast<float>(kmx[d]) * s_max;
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        if (g < g_cnt) {
                            float a = acc[g];
                            a = fmaf(smem_q_hi[g * D + d], fx, a);
                            a = fmaf(smem_q_lo[g * D + d], fn, a);
                            acc[g] = a;
                        }
                    }
                }
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    if (g < g_cnt) {
                        float val = acc[g];
                        #pragma unroll
                        for (int offset = 16; offset > 0; offset >>= 1) {
                            val += oasis_shfl_down_32(val, offset);
                        }
                        if (lane == 0) {
                            if (gqa_reduce_mode == 0) {
                                if ((g0 == 0 && g == 0) || isnan(val) || val > out_val[it]) {
                                    out_val[it] = val;
                                }
                            } else {
                                out_val[it] += val;
                            }
                        }
                    }
                }
            }
        }
        if (g0 + g_chunk_max < G) {
            __syncthreads();
        }
    }

    if (lane == 0) {
        float inv_g = 1.0f / static_cast<float>(G);
        #pragma unroll
        for (int it = 0; it < kBlocksPerWarp; ++it) {
            int32_t b = tile_start + it * kNumWarps + warp_id;
            if (b < tile_end) {
                if (b < elig_start || b >= elig_end) {
                    out_row[b] = -INFINITY;
                } else {
                    out_row[b] = (gqa_reduce_mode == 0) ? out_val[it] : (out_val[it] * inv_g);
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 1c. Fused SphereIndex INT4 WHT Scorer (D in {64, 128, 192, 256, 320, 512})
//     In-register warp-shuffle query RWHT + (qn_rope, qn_nope) norms +
//     vectorized uint4/uint2/uint32_t INT4 sub-warp dot products +
//     beta * (qn_rope * r_rope + qn_nope * r_nope) + GQA MAX/MEAN reduction.
// ----------------------------------------------------------------------------
// Grid: ((M + 63) / 64, H_kv), Block: 256 (8 warps)
template <typename Q_T, int D_CONST, int MIN_BLOCKS = (D_CONST == 512 ? 2 : 4)>
__global__ OASIS_LAUNCH_BOUNDS(256, MIN_BLOCKS) void sphere_score_blocks_int4_kernel(
    const Q_T* __restrict__ q,          // [H_q, D]
    const uint8_t* __restrict__ packed, // [H_kv, M, D/2]
    const float* __restrict__ scale,    // [H_kv, M]
    const __half* __restrict__ radii,   // [H_kv, M, 2]
    const float* __restrict__ signs,    // [D]
    float* __restrict__ scores_out,     // [H_kv, M]
    int32_t H_q,
    int32_t H_kv,
    int32_t M,
    int32_t B,
    int32_t local_blocks,
    int32_t rope_dim,
    int32_t elig_start,
    int32_t elig_end,
    const int32_t* __restrict__ d_seq_len_ptr,
    float beta,
    int32_t gqa_reduce_mode,            // 0 = max, 1 = mean
    uint64_t retrieval_head_mask
) {
    constexpr int NUM_WARPS = 8;
    constexpr int C = D_CONST / 64;
    constexpr int SUBWARP = (D_CONST == 64 || D_CONST == 128) ? 4 : (D_CONST == 512 ? 16 : 8);
    constexpr int SUBWARPS_PER_WARP = 32 / SUBWARP;
    constexpr int SUBWARPS_PER_CTA = NUM_WARPS * SUBWARPS_PER_WARP;
    constexpr int BLOCKS_PER_CTA = 64;
    constexpr int ITERS_PER_SUBWARP = BLOCKS_PER_CTA / SUBWARPS_PER_CTA;  // 1, 2, or 4
    constexpr int ELEMS_PER_LANE = D_CONST / SUBWARP;  // 16, 32, 24, 32, 40, 32
    constexpr int Q_TILE =
        (D_CONST <= 128) ? 32 :
        (D_CONST <= 256) ? 16 :
        (D_CONST == 320) ? 12 :
                           8;

    const int32_t tile_start = static_cast<int32_t>(blockIdx.x) * BLOCKS_PER_CTA;
    const int32_t h_kv = static_cast<int32_t>(blockIdx.y);
    if (h_kv >= H_kv || tile_start >= M) return;

    int32_t tile_end = tile_start + BLOCKS_PER_CTA;
    if (tile_end > M) tile_end = M;

    const int tid = threadIdx.x;
    float* __restrict__ out_row = scores_out + static_cast<int64_t>(h_kv) * M;

    if (!is_retrieval_head(retrieval_head_mask, h_kv)) {
        for (int32_t b = tile_start + tid; b < tile_end; b += 256) {
            out_row[b] = -INFINITY;
        }
        return;
    }

    if (d_seq_len_ptr != nullptr) {
        int32_t sl = *d_seq_len_ptr;
        int32_t nb = (sl > 0) ? ((sl + B - 1) / B) : 0;
        elig_end = nb - local_blocks;
        if (elig_end < 0) elig_end = 0;
        if (elig_end > M) elig_end = M;
    }

    if (tile_start >= elig_end || tile_end <= elig_start) {
        for (int32_t b = tile_start + tid; b < tile_end; b += 256) {
            out_row[b] = -INFINITY;
        }
        return;
    }

    __shared__ float smem_q[Q_TILE * D_CONST];
    __shared__ float smem_qn_rope[Q_TILE];
    __shared__ float smem_qn_nope[Q_TILE];

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int subwarp_id = tid / SUBWARP;
    const int gl = tid & (SUBWARP - 1);
    // CUDA participation mask of this lane's SUBWARP group. Sub-warps diverge on `b` in Stage 2,
    // so CUDA needs the partial mask; HIP ignores it (see oasis_shfl_xor_width).
    const unsigned int sub_mask =
        ((1u << SUBWARP) - 1u) << ((lane / SUBWARP) * SUBWARP);

    const int32_t G = H_q / H_kv;
    const float inv_g = 1.0f / static_cast<float>(G);
    const bool use_beta = (beta != 0.0f);

    const uint8_t* __restrict__ packed_base = packed + (static_cast<int64_t>(h_kv) * M) * (D_CONST / 2);
    const float* __restrict__ scale_base = scale + static_cast<int64_t>(h_kv) * M;
    const __half* __restrict__ radii_base = radii + (static_cast<int64_t>(h_kv) * M) * 2;

    float best[ITERS_PER_SUBWARP];
    #pragma unroll
    for (int it = 0; it < ITERS_PER_SUBWARP; ++it) {
        best[it] = (gqa_reduce_mode == 0) ? -INFINITY : 0.0f;
    }

    for (int32_t q0 = 0; q0 < G; q0 += Q_TILE) {
        int q_n = G - q0;
        if (q_n > Q_TILE) q_n = Q_TILE;

        // Stage 1: Warps transform q[q0 .. q0 + q_n) in registers and stage into transposed smem_q
        for (int ql = warp_id; ql < q_n; ql += NUM_WARPS) {
            int32_t g = q0 + ql;
            const Q_T* q_vec = q + static_cast<int64_t>(h_kv * G + g) * D_CONST;

            float v[2 * C];
            float sq_rope = 0.0f;
            float sq_nope = 0.0f;
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * lane;
                float2 pq = load_pair_f32<Q_T>(q_vec + d0);
                if (use_beta) {
                    if (d0 < rope_dim) {
                        sq_rope = fmaf(pq.x, pq.x, sq_rope);
                    } else {
                        sq_nope = fmaf(pq.x, pq.x, sq_nope);
                    }
                    if (d0 + 1 < rope_dim) {
                        sq_rope = fmaf(pq.y, pq.y, sq_rope);
                    } else {
                        sq_nope = fmaf(pq.y, pq.y, sq_nope);
                    }
                }
                float2 ps = load_pair_f32<float>(signs + d0);
                v[2 * c]     = pq.x * ps.x;
                v[2 * c + 1] = pq.y * ps.y;
            }

            if (use_beta) {
                sq_rope = warp_sum_f32(sq_rope);
                sq_nope = warp_sum_f32(sq_nope);
                if (lane == 0) {
                    smem_qn_rope[ql] = sqrtf(sq_rope);
                    smem_qn_nope[ql] = sqrtf(sq_nope);
                }
            }

            warp_wht_inplace<D_CONST>(v, lane);

            float* sq_dst = smem_q + ql * D_CONST;
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                int d0 = c * 64 + 2 * lane;
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int d = d0 + r;
                    int dst_gl;
                    int dst_k;
                    if constexpr (D_CONST == 64) {
                        dst_gl = d >> 4;
                        dst_k = d & 15;
                    } else if constexpr (D_CONST == 128 || D_CONST == 256 || D_CONST == 512) {
                        dst_gl = d >> 5;
                        dst_k = d & 31;
                    } else {
                        dst_gl = (d >> 3) & 7;
                        dst_k = ((d >> 6) << 3) | (d & 7);
                    }
                    sq_dst[dst_k * SUBWARP + dst_gl] = v[2 * c + r];
                }
            }
        }
        __syncthreads();

        // Stage 2: Score each sub-warp's blocks against ql in [0, q_n)
        #pragma unroll
        for (int it = 0; it < ITERS_PER_SUBWARP; ++it) {
            int32_t b = tile_start + it * SUBWARPS_PER_CTA + subwarp_id;
            if (b >= tile_end) continue;
            if (b < elig_start || b >= elig_end) {
                if (q0 == 0 && gl == 0) {
                    out_row[b] = -INFINITY;
                }
                continue;
            }

            const uint8_t* p_blk = packed_base + static_cast<int64_t>(b) * (D_CONST / 2);
            float kv[ELEMS_PER_LANE];

            if constexpr (D_CONST == 64) {
                const uint8_t* p = p_blk + gl * 8;
                uint2 raw;
                if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
                    raw = *reinterpret_cast<const uint2*>(p);
                } else {
                    memcpy(&raw, p, sizeof(raw));
                }
                unpack_u32_to_8f(raw.x, kv + 0);
                unpack_u32_to_8f(raw.y, kv + 8);
            } else if constexpr (D_CONST == 128 || D_CONST == 256 || D_CONST == 512) {
                const uint8_t* p = p_blk + gl * 16;
                uint4 raw;
                if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
                    raw = *reinterpret_cast<const uint4*>(p);
                } else {
                    memcpy(&raw, p, sizeof(raw));
                }
                unpack_u32_to_8f(raw.x, kv + 0);
                unpack_u32_to_8f(raw.y, kv + 8);
                unpack_u32_to_8f(raw.z, kv + 16);
                unpack_u32_to_8f(raw.w, kv + 24);
            } else {
                #pragma unroll
                for (int u = 0; u < C; ++u) {
                    const uint8_t* p = p_blk + (u * 8 + gl) * 4;
                    uint32_t w;
                    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
                        w = *reinterpret_cast<const uint32_t*>(p);
                    } else {
                        memcpy(&w, p, sizeof(w));
                    }
                    unpack_u32_to_8f(w, kv + u * 8);
                }
            }

            float sc = 0.0f;
            float r_rope = 0.0f;
            float r_nope = 0.0f;
            if (gl == 0) {
                sc = scale_base[b];
                if (use_beta) {
                    const __half* rp = radii_base + static_cast<int64_t>(b) * 2;
                    if ((reinterpret_cast<uintptr_t>(rp) & 3u) == 0u) {
                        float2 r2 = __half22float2(*reinterpret_cast<const __half2*>(rp));
                        r_rope = r2.x;
                        r_nope = r2.y;
                    } else {
                        r_rope = __half2float(rp[0]);
                        r_nope = __half2float(rp[1]);
                    }
                }
            }

            float cur_best = best[it];
            for (int ql = 0; ql < q_n; ++ql) {
                const float* sq_ptr = smem_q + ql * D_CONST + gl;
                float acc = 0.0f;
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_LANE; ++k) {
                    acc = fmaf(sq_ptr[k * SUBWARP], kv[k], acc);
                }
                #pragma unroll
                // xor tree: lane gl == 0 sums in exactly the same order as the previous
                // __shfl_down_sync tree ((a0 + a_{w/2}) + ...), so the score is bit-identical.
                for (int offset = SUBWARP >> 1; offset > 0; offset >>= 1) {
                    acc += oasis_shfl_xor_width(acc, offset, SUBWARP, sub_mask);
                }
                if (gl == 0) {
                    float score = acc * sc;
                    if (use_beta) {
                        score = fmaf(
                            beta,
                            fmaf(smem_qn_rope[ql], r_rope, smem_qn_nope[ql] * r_nope),
                            score
                        );
                    }
                    if (gqa_reduce_mode == 0) {
                        if ((q0 == 0 && ql == 0) || isnan(score) || score > cur_best) {
                            cur_best = score;
                        }
                    } else {
                        cur_best += score;
                    }
                }
            }
            best[it] = cur_best;
        }

        if (q0 + Q_TILE < G) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int it = 0; it < ITERS_PER_SUBWARP; ++it) {
        int32_t b = tile_start + it * SUBWARPS_PER_CTA + subwarp_id;
        if (b < tile_end && b >= elig_start && b < elig_end && gl == 0) {
            out_row[b] = (gqa_reduce_mode == 0) ? best[it] : (best[it] * inv_g);
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Fused 1-Launch Radix Top-K + Bitonic Sort + SMEM-Staged Delta Select &
//    Capped LRS Eviction + In-Place Page-Table Rebind (ZERO external libs!)
// ----------------------------------------------------------------------------
// Grid: (H_kv), Block: 256 (8 warps)
// Static shared memory: ~33 KB (fits all SM architectures with headroom).
__device__ __forceinline__ bool lrs_victim_better(
    int32_t a_rel, int32_t a_empty, int64_t a_lrs,
    int32_t b_rel, int32_t b_empty, int64_t b_lrs
) {
    if (a_rel < 0) return false;
    if (b_rel < 0) return true;
    if (a_empty != b_empty) return a_empty > b_empty;
    if (a_empty) return a_rel < b_rel;
    if (a_lrs != b_lrs) return a_lrs < b_lrs;
    return a_rel < b_rel;
}

__global__ void topk_delta_select_evict_rebind_kernel(
    const float* __restrict__ scores,          // [H_kv, M]
    int32_t* __restrict__ gpu_to_cpu,          // [H_kv, W] updated in place
    int32_t* __restrict__ cpu_to_gpu,          // [H_kv, M] updated in place
    int64_t* __restrict__ last_selected_step,  // [H_kv, W] updated in place
    int32_t* __restrict__ src_cpu_blocks,      // [H_kv, C] output
    int32_t* __restrict__ dst_gpu_slots,       // [H_kv, C] output
    uint8_t* __restrict__ admit_valid,         // [H_kv, C] output
    int32_t* __restrict__ topk_out,            // optional [H_kv, K] output (may be nullptr)
    uint64_t* __restrict__ admitted_counter,   // optional [1] atomic counter
    int32_t H_kv,
    int32_t M,
    int32_t W,
    int32_t B,
    int32_t local_blocks,
    int32_t sink,
    int32_t lstart,
    int32_t elig_start,
    int32_t elig_end,
    const int32_t* __restrict__ d_seq_len_ptr,
    const int64_t* __restrict__ d_step_ptr,
    int32_t C,
    int64_t step,
    uint64_t retrieval_head_mask,
    bool successor_cofetch = false
) {
    int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    if (d_seq_len_ptr != nullptr) {
        int32_t sl = *d_seq_len_ptr;
        int32_t nb = (sl > 0) ? ((sl + B - 1) / B) : 0;
        elig_end = nb - local_blocks;
        if (elig_end < 0) elig_end = 0;
        if (elig_end > M) elig_end = M;
    }
    if (d_step_ptr != nullptr) {
        step = *d_step_ptr;
    }

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int32_t s_cnt = lstart - sink;

    // Zero outputs
    for (int32_t j = tid; j < C; j += 256) {
        src_cpu_blocks[h * C + j] = -1;
        dst_gpu_slots[h * C + j] = -1;
        admit_valid[h * C + j] = 0;
    }
    if (topk_out != nullptr) {
        for (int32_t j = tid; j < s_cnt; j += 256) {
            topk_out[h * s_cnt + j] = -1;
        }
    }

    // 2-group local-only head skip: retain only sink + recent local ring, zero host gather/eviction
    if (!is_retrieval_head(retrieval_head_mask, h)) return;

    int32_t n_elig = elig_end - elig_start;
    if (n_elig <= 0 || s_cnt <= 0) return;

    int32_t K_req = (s_cnt < n_elig) ? s_cnt : n_elig;
    if (K_req > kMaxSparseSlots) K_req = kMaxSparseSlots;

    // Union s_top_u (live during radix/sort) with s_sparse_g2c (live during eviction)
    // to keep total static shared memory <= 43 KB while staging all sparse metadata in SMEM.
    union SharedStage {
        uint32_t top_u[kMaxSparseSlots];
        int32_t  sparse_g2c[kMaxSparseSlots];
    };
    __shared__ SharedStage s_stage;
    __shared__ int32_t  s_top_blk[kMaxSparseSlots];
    __shared__ int32_t  s_top_slot[kMaxSparseSlots];
    __shared__ int64_t  s_sparse_lrs[kMaxSparseSlots];
    __shared__ uint32_t s_prot[64];
    __shared__ int32_t  s_misses[kMaxTransferCap];
    __shared__ int32_t  s_n_miss;
    __shared__ int32_t  s_best_rel;
    __shared__ int32_t  s_red_rel[8];
    __shared__ int32_t  s_red_empty[8];
    __shared__ int64_t  s_red_lrs[8];
    __shared__ uint32_t s_hist[256];
    __shared__ int32_t  s_warp_gt[8];
    __shared__ int32_t  s_warp_eq[8];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ uint32_t s_remaining;
    __shared__ uint32_t s_n_greater;
    __shared__ uint32_t s_total_valid;
    __shared__ int32_t  s_gt_offset;
    __shared__ int32_t  s_eq_offset;
    __shared__ int32_t  s_chunk_gt_base;
    __shared__ int32_t  s_chunk_eq_base;

    const float* score_row = scores + static_cast<int64_t>(h) * M;

    // Pass 0 (bits 24..31) + total valid (non-NaN, != -INFINITY) count
    s_hist[tid] = 0u;
    __syncthreads();
    for (int32_t b = elig_start + tid; b < elig_end; b += 256) {
        float sc = read_effective_quest_score(score_row, b, elig_start, successor_cofetch);
        if (is_valid_quest_score(sc)) {
            uint32_t u = float_to_ordered_u32(sc);
            atomicAdd(&s_hist[u >> 24], 1u);
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t tot = 0u;
        for (int bin = 255; bin >= 0; --bin) {
            tot += s_hist[bin];
        }
        s_total_valid = tot;
        s_prefix = 0u;
        s_mask = 0u;
        s_n_greater = 0u;
        s_remaining = static_cast<uint32_t>(K_req);
        if (tot > static_cast<uint32_t>(K_req)) {
            uint32_t acc = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                uint32_t cnt = s_hist[bin];
                if (acc + cnt >= static_cast<uint32_t>(K_req)) {
                    s_n_greater = acc;
                    s_remaining = static_cast<uint32_t>(K_req) - acc;
                    s_prefix = static_cast<uint32_t>(bin) << 24;
                    s_mask = 0xff000000u;
                    break;
                }
                acc += cnt;
            }
        }
    }
    __syncthreads();

    uint32_t total_valid = s_total_valid;
    if (total_valid == 0u) return;

    int32_t K_eff = 0;
    if (total_valid <= static_cast<uint32_t>(K_req)) {
        // Collect all valid elements directly in ascending block order
        K_eff = static_cast<int32_t>(total_valid);
        if (tid == 0) s_gt_offset = 0;
        __syncthreads();

        for (int32_t base = elig_start; base < elig_end; base += 256) {
            int32_t b = base + tid;
            bool valid = false;
            uint32_t u = 0u;
            if (b < elig_end) {
                float sc = read_effective_quest_score(score_row, b, elig_start, successor_cofetch);
                if (is_valid_quest_score(sc)) {
                    valid = true;
                    u = float_to_ordered_u32(sc);
                }
            }
            uint32_t wmask = oasis_ballot_32(valid);
            uint32_t lane_mask = (1u << lane) - 1u;
            int32_t intra = __popc(wmask & lane_mask);
            if (lane == 0) s_warp_gt[warp_id] = __popc(wmask);
            __syncthreads();
            if (tid == 0) {
                int32_t sum = 0;
                for (int w = 0; w < 8; ++w) {
                    int32_t c = s_warp_gt[w];
                    s_warp_gt[w] = sum;
                    sum += c;
                }
                s_chunk_gt_base = s_gt_offset;
                s_gt_offset += sum;
            }
            __syncthreads();
            if (valid) {
                int32_t dst = s_chunk_gt_base + s_warp_gt[warp_id] + intra;
                if (dst < K_eff) {
                    s_stage.top_u[dst] = u;
                    s_top_blk[dst] = b;
                }
            }
            __syncthreads();
        }
    } else {
        // Passes 1, 2, 3 (bits 16..23, 8..15, 0..7)
        K_eff = K_req;
        #pragma unroll
        for (int pass = 1; pass < 4; ++pass) {
            int shift = 24 - pass * 8;
            s_hist[tid] = 0u;
            __syncthreads();
            uint32_t cur_mask = s_mask;
            uint32_t cur_prefix = s_prefix;
            for (int32_t b = elig_start + tid; b < elig_end; b += 256) {
                float sc = read_effective_quest_score(score_row, b, elig_start, successor_cofetch);
                if (is_valid_quest_score(sc)) {
                    uint32_t u = float_to_ordered_u32(sc);
                    if ((u & cur_mask) == cur_prefix) {
                        atomicAdd(&s_hist[(u >> shift) & 0xffu], 1u);
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u;
                uint32_t rem = s_remaining;
                for (int bin = 255; bin >= 0; --bin) {
                    uint32_t cnt = s_hist[bin];
                    if (acc + cnt >= rem) {
                        s_n_greater += acc;
                        s_remaining = rem - acc;
                        s_prefix |= (static_cast<uint32_t>(bin) << shift);
                        s_mask |= (0xffu << shift);
                        break;
                    }
                    acc += cnt;
                }
            }
            __syncthreads();
        }

        uint32_t thresh_u = s_prefix;
        int32_t n_gt = static_cast<int32_t>(s_n_greater);
        int32_t n_eq_need = K_eff - n_gt;

        if (tid == 0) {
            s_gt_offset = 0;
            s_eq_offset = 0;
        }
        __syncthreads();

        for (int32_t base = elig_start; base < elig_end; base += 256) {
            int32_t b = base + tid;
            bool is_gt = false;
            bool is_eq = false;
            uint32_t u = 0u;
            if (b < elig_end) {
                float sc = read_effective_quest_score(score_row, b, elig_start, successor_cofetch);
                if (is_valid_quest_score(sc)) {
                    u = float_to_ordered_u32(sc);
                    is_gt = (u > thresh_u);
                    is_eq = (u == thresh_u);
                }
            }
            uint32_t m_gt = oasis_ballot_32(is_gt);
            uint32_t m_eq = oasis_ballot_32(is_eq);
            uint32_t lane_mask = (1u << lane) - 1u;
            int32_t intra_gt = __popc(m_gt & lane_mask);
            int32_t intra_eq = __popc(m_eq & lane_mask);
            if (lane == 0) {
                s_warp_gt[warp_id] = __popc(m_gt);
                s_warp_eq[warp_id] = __popc(m_eq);
            }
            __syncthreads();
            if (tid == 0) {
                int32_t sum_gt = 0;
                int32_t sum_eq = 0;
                for (int w = 0; w < 8; ++w) {
                    int32_t cg = s_warp_gt[w];
                    int32_t ce = s_warp_eq[w];
                    s_warp_gt[w] = sum_gt;
                    s_warp_eq[w] = sum_eq;
                    sum_gt += cg;
                    sum_eq += ce;
                }
                s_chunk_gt_base = s_gt_offset;
                s_gt_offset += sum_gt;
                s_chunk_eq_base = s_eq_offset;
                s_eq_offset += sum_eq;
            }
            __syncthreads();
            if (is_gt) {
                int32_t dst = s_chunk_gt_base + s_warp_gt[warp_id] + intra_gt;
                if (dst < n_gt) {
                    s_stage.top_u[dst] = u;
                    s_top_blk[dst] = b;
                }
            }
            if (is_eq) {
                int32_t eq_idx = s_chunk_eq_base + s_warp_eq[warp_id] + intra_eq;
                if (eq_idx < n_eq_need) {
                    int32_t dst = n_gt + eq_idx;
                    s_stage.top_u[dst] = u;
                    s_top_blk[dst] = b;
                }
            }
            __syncthreads();
        }
    }

    // Parallel Bitonic Sort of s_stage.top_u / s_top_blk [0..P-1]
    // Order: descending score (u), tie-break ascending block index (blk).
    int32_t P = 1;
    while (P < K_eff) P <<= 1;
    for (int32_t i = K_eff + tid; i < P; i += 256) {
        s_stage.top_u[i] = 0u;
        s_top_blk[i] = -1;
    }
    __syncthreads();

    for (int32_t k = 2; k <= P; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            for (int32_t idx = tid; idx < P; idx += 256) {
                int32_t ixj = idx ^ j;
                if (ixj > idx) {
                    bool asc_dir = ((idx & k) == 0);
                    uint32_t ua = s_stage.top_u[idx];
                    int32_t  ba = s_top_blk[idx];
                    uint32_t ub = s_stage.top_u[ixj];
                    int32_t  bb = s_top_blk[ixj];
                    bool should_swap = asc_dir
                        ? topk_comes_before(ub, bb, ua, ba)
                        : topk_comes_before(ua, ba, ub, bb);
                    if (should_swap) {
                        s_stage.top_u[idx] = ub;
                        s_top_blk[idx] = bb;
                        s_stage.top_u[ixj] = ua;
                        s_top_blk[ixj] = ba;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (topk_out != nullptr) {
        for (int32_t i = tid; i < K_eff; i += 256) {
            topk_out[h * s_cnt + i] = s_top_blk[i];
        }
    }

    // Ensure all threads finished reading s_stage.top_u before reusing union as s_stage.sparse_g2c
    __syncthreads();

    // Stage sparse-region gpu_to_cpu and last_selected_step in shared memory (coalesced 256-thread load)
    int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
    int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
    int64_t* lrs_row = last_selected_step + static_cast<int64_t>(h) * W;

    for (int32_t rel = tid; rel < s_cnt; rel += 256) {
        s_stage.sparse_g2c[rel] = g2c[sink + rel];
        s_sparse_lrs[rel] = lrs_row[sink + rel];
    }
    __syncthreads();

    // Parallel Delta Selection + Capped LRS Eviction + In-Place Page-Table Rebind
    // Preserves exact sequential tie-breaking while eliminating single-thread DRAM & SMEM bottlenecks.
    int n_words = (s_cnt + 31) >> 5;
    if (n_words > 64) n_words = 64;
    if (tid < n_words) {
        s_prot[tid] = 0u;
    }
    __syncthreads();

    // 1) Parallel c2g lookup across all 256 threads + parallel hit protection & LRS refresh.
    //    Distinct s_top_blk[i] values map to distinct resident slots, so s_sparse_lrs[rel] writes
    //    are disjoint and atomicOr on s_prot is race-free.
    for (int32_t i = tid; i < K_eff; i += 256) {
        int32_t blk = s_top_blk[i];
        int32_t slot = (blk >= 0 && blk < M) ? c2g[blk] : INT32_MIN;
        s_top_slot[i] = slot;
        if (slot >= sink && slot < lstart) {
            int32_t rel = slot - sink;
            if (rel < kMaxSparseSlots) {
                atomicOr(&s_prot[rel >> 5], 1u << (rel & 31));
                s_sparse_lrs[rel] = step;
            }
        }
    }
    __syncthreads();

    // Gather up to max_c misses in exact descending Top-K order from SMEM (no global loads)
    if (tid == 0) {
        int32_t max_c = (C < kMaxTransferCap) ? C : kMaxTransferCap;
        int32_t n_miss = 0;
        for (int32_t i = 0; i < K_eff && n_miss < max_c; ++i) {
            int32_t slot = s_top_slot[i];
            if (slot < 0 && slot != INT32_MIN) {
                s_misses[n_miss++] = s_top_blk[i];
            }
        }
        s_n_miss = n_miss;
    }
    __syncthreads();

    // 2) For each miss, run a 256-thread parallel argmin over unprotected sparse slots in SMEM:
    //    empty slots beat occupied (tie-break: smallest rel); occupied tie-break: oldest LRS, then smallest rel.
    const int32_t n_miss_total = s_n_miss;
    uint64_t admitted_local = 0u;
    for (int32_t j = 0; j < n_miss_total; ++j) {
        int32_t my_rel = -1;
        int32_t my_empty = 0;
        int64_t my_lrs = (1LL << 62);

        for (int32_t rel = tid; rel < s_cnt; rel += 256) {
            if (rel < kMaxSparseSlots && (s_prot[rel >> 5] & (1u << (rel & 31)))) continue;
            int32_t cur_cpu = s_stage.sparse_g2c[rel];
            int32_t cand_empty = (cur_cpu < 0) ? 1 : 0;
            int64_t cand_lrs = cand_empty ? 0LL : s_sparse_lrs[rel];
            if (lrs_victim_better(rel, cand_empty, cand_lrs, my_rel, my_empty, my_lrs)) {
                my_rel = rel;
                my_empty = cand_empty;
                my_lrs = cand_lrs;
            }
        }

        // Intra-warp reduction
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            int32_t o_rel = oasis_shfl_down_32(my_rel, offset);
            int32_t o_empty = oasis_shfl_down_32(my_empty, offset);
            int64_t o_lrs = static_cast<int64_t>(
                oasis_shfl_down_32(static_cast<long long>(my_lrs), offset)
            );
            if (lrs_victim_better(o_rel, o_empty, o_lrs, my_rel, my_empty, my_lrs)) {
                my_rel = o_rel;
                my_empty = o_empty;
                my_lrs = o_lrs;
            }
        }

        if (lane == 0) {
            s_red_rel[warp_id] = my_rel;
            s_red_empty[warp_id] = my_empty;
            s_red_lrs[warp_id] = my_lrs;
        }
        __syncthreads();

        if (tid == 0) {
            int32_t best_rel = -1;
            int32_t best_empty = 0;
            int64_t best_lrs = (1LL << 62);
            for (int w = 0; w < 8; ++w) {
                if (lrs_victim_better(s_red_rel[w], s_red_empty[w], s_red_lrs[w],
                                      best_rel, best_empty, best_lrs)) {
                    best_rel = s_red_rel[w];
                    best_empty = s_red_empty[w];
                    best_lrs = s_red_lrs[w];
                }
            }
            s_best_rel = best_rel;
            if (best_rel >= 0) {
                int32_t best_slot = sink + best_rel;
                if (best_rel < kMaxSparseSlots) {
                    s_prot[best_rel >> 5] |= (1u << (best_rel & 31));
                }
                int32_t old_cpu = s_stage.sparse_g2c[best_rel];
                if (old_cpu >= 0 && old_cpu < M) {
                    c2g[old_cpu] = -1;
                }
                int32_t new_cpu = s_misses[j];
                s_stage.sparse_g2c[best_rel] = new_cpu;
                c2g[new_cpu] = best_slot;
                s_sparse_lrs[best_rel] = step;

                src_cpu_blocks[h * C + j] = new_cpu;
                dst_gpu_slots[h * C + j] = best_slot;
                admit_valid[h * C + j] = 1;
                admitted_local++;
            }
        }
        __syncthreads();
        if (s_best_rel < 0) break;
    }

    if (tid == 0 && admitted_local > 0u && admitted_counter != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(admitted_counter),
                  static_cast<unsigned long long>(admitted_local));
    }
    __syncthreads();

    // Coalesced write-back of updated sparse gpu_to_cpu and last_selected_step to global memory
    for (int32_t rel = tid; rel < s_cnt; rel += 256) {
        g2c[sink + rel] = s_stage.sparse_g2c[rel];
        lrs_row[sink + rel] = s_sparse_lrs[rel];
    }
}

// ----------------------------------------------------------------------------
// 3. Zero-Copy UVA Pinned Host INT8 -> GPU Hot Slab Gather (HND & NHD unified)
// ----------------------------------------------------------------------------
// Grid: (H_kv * C), Block: 256
template <typename F>
__global__ void uva_gather_hot_slab_int8_kernel(
    const int8_t* __restrict__ cpu_k,          // [H_kv, M, B, D] UVA device ptr
    const int8_t* __restrict__ cpu_v,          // [H_kv, M, B, D] UVA device ptr
    const float* __restrict__ cpu_k_scale,     // [H_kv, M, B] UVA device ptr
    const float* __restrict__ cpu_v_scale,     // [H_kv, M, B] UVA device ptr
    F* __restrict__ hot_k,                     // HND [H_kv, W, B, D] or NHD [W, B, H_kv, D]
    F* __restrict__ hot_v,
    const int32_t* __restrict__ src_cpu_blocks, // [H_kv, C]
    const int32_t* __restrict__ dst_gpu_slots,  // [H_kv, C]
    const uint8_t* __restrict__ admit_valid,    // [H_kv, C]
    int32_t H_kv,
    int32_t C,
    int32_t M,
    int32_t W,
    int32_t B,
    int32_t D,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride
) {
    int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= H_kv * C || !admit_valid[task]) return;

    int32_t h = task / C;
    int32_t src_b = src_cpu_blocks[task];
    int32_t dst_s = dst_gpu_slots[task];
    if (h >= H_kv || src_b < 0 || src_b >= M || dst_s < 0 || dst_s >= W) return;

    int64_t block_elems = static_cast<int64_t>(B) * D;
    int64_t src_blk_idx = static_cast<int64_t>(h) * M + src_b;
    const int8_t* src_k = cpu_k + src_blk_idx * block_elems;
    const int8_t* src_v = cpu_v + src_blk_idx * block_elems;
    const float* sk_ptr = cpu_k_scale + src_blk_idx * B;
    const float* sv_ptr = cpu_v_scale + src_blk_idx * B;

    int64_t dst_base = static_cast<int64_t>(h) * hot_head_stride +
                       static_cast<int64_t>(dst_s) * hot_slot_stride;
    F* dst_k_base = hot_k + dst_base;
    F* dst_v_base = hot_v + dst_base;

    // Coalesced 32-bit (4x int8) PCIe reads when D % 4 == 0 and aligned
    if ((D & 3) == 0 &&
        (((reinterpret_cast<uintptr_t>(src_k) | reinterpret_cast<uintptr_t>(src_v)) & 3u) == 0u)) {
        int64_t vecs = block_elems >> 2;
        const uint32_t* sk4 = reinterpret_cast<const uint32_t*>(src_k);
        const uint32_t* sv4 = reinterpret_cast<const uint32_t*>(src_v);
        for (int64_t v = threadIdx.x; v < vecs; v += blockDim.x) {
            int64_t base = v << 2;
            int64_t tok = base / D;
            int64_t d0 = base - tok * D;
            float ks = sk_ptr[tok];
            float vs = sv_ptr[tok];

            uint32_t pk = sk4[v];
            uint32_t pv = sv4[v];
            int8_t ck[4];
            int8_t cv[4];
            memcpy(ck, &pk, sizeof(ck));
            memcpy(cv, &pv, sizeof(cv));

            int64_t dst_off = tok * hot_tok_stride + d0;
            dst_k_base[dst_off + 0] = from_f32<F>(static_cast<float>(ck[0]) * ks);
            dst_k_base[dst_off + 1] = from_f32<F>(static_cast<float>(ck[1]) * ks);
            dst_k_base[dst_off + 2] = from_f32<F>(static_cast<float>(ck[2]) * ks);
            dst_k_base[dst_off + 3] = from_f32<F>(static_cast<float>(ck[3]) * ks);

            dst_v_base[dst_off + 0] = from_f32<F>(static_cast<float>(cv[0]) * vs);
            dst_v_base[dst_off + 1] = from_f32<F>(static_cast<float>(cv[1]) * vs);
            dst_v_base[dst_off + 2] = from_f32<F>(static_cast<float>(cv[2]) * vs);
            dst_v_base[dst_off + 3] = from_f32<F>(static_cast<float>(cv[3]) * vs);
        }
    } else {
        for (int64_t idx = threadIdx.x; idx < block_elems; idx += blockDim.x) {
            int64_t tok = idx / D;
            int64_t d = idx - tok * D;
            float ks = sk_ptr[tok];
            float vs = sv_ptr[tok];
            int64_t dst_off = tok * hot_tok_stride + d;
            dst_k_base[dst_off] = from_f32<F>(static_cast<float>(src_k[idx]) * ks);
            dst_v_base[dst_off] = from_f32<F>(static_cast<float>(src_v[idx]) * vs);
        }
    }
}

// Non-UVA fallback: dequantize packed GPU-staged INT8 blocks -> hot slab (bit-identical to UVA gather)
// Grid: (n_valid), Block: 256
template <typename F>
__global__ void staged_gather_hot_slab_int8_kernel(
    const int8_t* __restrict__ stage_k,        // [n_valid, B * D] GPU staging
    const int8_t* __restrict__ stage_v,        // [n_valid, B * D] GPU staging
    const float* __restrict__ stage_k_scale,   // [n_valid, B] GPU staging
    const float* __restrict__ stage_v_scale,   // [n_valid, B] GPU staging
    const int32_t* __restrict__ task_h,        // [n_valid]
    const int32_t* __restrict__ task_dst_slot, // [n_valid]
    F* __restrict__ hot_k,
    F* __restrict__ hot_v,
    int32_t n_valid,
    int32_t H_kv,
    int32_t W,
    int32_t B,
    int32_t D,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride
) {
    int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= n_valid) return;

    int32_t h = task_h[task];
    int32_t dst_s = task_dst_slot[task];
    if (h < 0 || h >= H_kv || dst_s < 0 || dst_s >= W) return;

    int64_t block_elems = static_cast<int64_t>(B) * D;
    const int8_t* src_k = stage_k + static_cast<int64_t>(task) * block_elems;
    const int8_t* src_v = stage_v + static_cast<int64_t>(task) * block_elems;
    const float* sk_ptr = stage_k_scale + static_cast<int64_t>(task) * B;
    const float* sv_ptr = stage_v_scale + static_cast<int64_t>(task) * B;

    int64_t dst_base = static_cast<int64_t>(h) * hot_head_stride +
                       static_cast<int64_t>(dst_s) * hot_slot_stride;
    F* dst_k_base = hot_k + dst_base;
    F* dst_v_base = hot_v + dst_base;

    if ((D & 3) == 0 &&
        (((reinterpret_cast<uintptr_t>(src_k) | reinterpret_cast<uintptr_t>(src_v)) & 3u) == 0u)) {
        int64_t vecs = block_elems >> 2;
        const uint32_t* sk4 = reinterpret_cast<const uint32_t*>(src_k);
        const uint32_t* sv4 = reinterpret_cast<const uint32_t*>(src_v);
        for (int64_t v = threadIdx.x; v < vecs; v += blockDim.x) {
            int64_t base = v << 2;
            int64_t tok = base / D;
            int64_t d0 = base - tok * D;
            float ks = sk_ptr[tok];
            float vs = sv_ptr[tok];

            uint32_t pk = sk4[v];
            uint32_t pv = sv4[v];
            int8_t ck[4];
            int8_t cv[4];
            memcpy(ck, &pk, sizeof(ck));
            memcpy(cv, &pv, sizeof(cv));

            int64_t dst_off = tok * hot_tok_stride + d0;
            dst_k_base[dst_off + 0] = from_f32<F>(static_cast<float>(ck[0]) * ks);
            dst_k_base[dst_off + 1] = from_f32<F>(static_cast<float>(ck[1]) * ks);
            dst_k_base[dst_off + 2] = from_f32<F>(static_cast<float>(ck[2]) * ks);
            dst_k_base[dst_off + 3] = from_f32<F>(static_cast<float>(ck[3]) * ks);

            dst_v_base[dst_off + 0] = from_f32<F>(static_cast<float>(cv[0]) * vs);
            dst_v_base[dst_off + 1] = from_f32<F>(static_cast<float>(cv[1]) * vs);
            dst_v_base[dst_off + 2] = from_f32<F>(static_cast<float>(cv[2]) * vs);
            dst_v_base[dst_off + 3] = from_f32<F>(static_cast<float>(cv[3]) * vs);
        }
    } else {
        for (int64_t idx = threadIdx.x; idx < block_elems; idx += blockDim.x) {
            int64_t tok = idx / D;
            int64_t d = idx - tok * D;
            float ks = sk_ptr[tok];
            float vs = sv_ptr[tok];
            int64_t dst_off = tok * hot_tok_stride + d;
            dst_k_base[dst_off] = from_f32<F>(static_cast<float>(src_k[idx]) * ks);
            dst_v_base[dst_off] = from_f32<F>(static_cast<float>(src_v[idx]) * vs);
        }
    }
}

// ----------------------------------------------------------------------------
// 3b. Zero-Copy UVA & Staged Pinned Host WHT-INT4 -> GPU Hot Slab Gather
// ----------------------------------------------------------------------------
// Grid: (H_kv * C), Block: 256 (8 warps)
template <typename F, int D_CONST>
__global__ void uva_gather_hot_slab_wht_int4_kernel(
    const int8_t* __restrict__ cpu_k,          // [H_kv, M, B, D_CONST/2] UVA device ptr
    const int8_t* __restrict__ cpu_v,          // [H_kv, M, B, D_CONST/2] UVA device ptr
    const float* __restrict__ cpu_k_scale,     // [H_kv, M, B] UVA device ptr
    const float* __restrict__ cpu_v_scale,     // [H_kv, M, B] UVA device ptr
    const float* __restrict__ wht_signs,       // [D_CONST]
    F* __restrict__ hot_k,                     // HND [H_kv, W, B, D] or NHD [W, B, H_kv, D]
    F* __restrict__ hot_v,
    const int32_t* __restrict__ src_cpu_blocks, // [H_kv, C]
    const int32_t* __restrict__ dst_gpu_slots,  // [H_kv, C]
    const uint8_t* __restrict__ admit_valid,    // [H_kv, C]
    int32_t H_kv,
    int32_t C,
    int32_t M,
    int32_t W,
    int32_t B,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride
) {
    int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= H_kv * C || !admit_valid[task]) return;

    int32_t h = task / C;
    int32_t src_b = src_cpu_blocks[task];
    int32_t dst_s = dst_gpu_slots[task];
    if (h >= H_kv || src_b < 0 || src_b >= M || dst_s < 0 || dst_s >= W) return;

    constexpr int32_t D_HALF = D_CONST / 2;
    int64_t block_bytes = static_cast<int64_t>(B) * D_HALF;
    int64_t src_blk_idx = static_cast<int64_t>(h) * M + src_b;
    const uint8_t* src_k = reinterpret_cast<const uint8_t*>(cpu_k) + src_blk_idx * block_bytes;
    const uint8_t* src_v = reinterpret_cast<const uint8_t*>(cpu_v) + src_blk_idx * block_bytes;
    const float* sk_ptr = cpu_k_scale + src_blk_idx * B;
    const float* sv_ptr = cpu_v_scale + src_blk_idx * B;

    int64_t dst_base = static_cast<int64_t>(h) * hot_head_stride +
                       static_cast<int64_t>(dst_s) * hot_slot_stride;
    F* dst_k_base = hot_k + dst_base;
    F* dst_v_base = hot_v + dst_base;

    int warp_id = static_cast<int>(threadIdx.x) >> 5;
    int lane = static_cast<int>(threadIdx.x) & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_token_from_wht_int4_warp<F, D_CONST>(
            src_k + static_cast<int64_t>(tok) * D_HALF,
            src_v + static_cast<int64_t>(tok) * D_HALF,
            sk_ptr[tok],
            sv_ptr[tok],
            wht_signs,
            dst_k_base + static_cast<int64_t>(tok) * hot_tok_stride,
            dst_v_base + static_cast<int64_t>(tok) * hot_tok_stride,
            lane
        );
    }
}

// Non-UVA fallback: dequantize GPU-staged WHT-INT4 blocks -> hot slab
// Grid: (n_valid), Block: 256 (8 warps)
template <typename F, int D_CONST>
__global__ void staged_gather_hot_slab_wht_int4_kernel(
    const int8_t* __restrict__ stage_k,        // [n_valid, B * D_CONST/2]
    const int8_t* __restrict__ stage_v,        // [n_valid, B * D_CONST/2]
    const float* __restrict__ stage_k_scale,   // [n_valid, B]
    const float* __restrict__ stage_v_scale,   // [n_valid, B]
    const float* __restrict__ wht_signs,       // [D_CONST]
    const int32_t* __restrict__ task_h,        // [n_valid]
    const int32_t* __restrict__ task_dst_slot, // [n_valid]
    F* __restrict__ hot_k,
    F* __restrict__ hot_v,
    int32_t n_valid,
    int32_t H_kv,
    int32_t W,
    int32_t B,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride
) {
    int32_t task = static_cast<int32_t>(blockIdx.x);
    if (task >= n_valid) return;

    int32_t h = task_h[task];
    int32_t dst_s = task_dst_slot[task];
    if (h < 0 || h >= H_kv || dst_s < 0 || dst_s >= W) return;

    constexpr int32_t D_HALF = D_CONST / 2;
    int64_t block_bytes = static_cast<int64_t>(B) * D_HALF;
    const uint8_t* src_k = reinterpret_cast<const uint8_t*>(stage_k) + static_cast<int64_t>(task) * block_bytes;
    const uint8_t* src_v = reinterpret_cast<const uint8_t*>(stage_v) + static_cast<int64_t>(task) * block_bytes;
    const float* sk_ptr = stage_k_scale + static_cast<int64_t>(task) * B;
    const float* sv_ptr = stage_v_scale + static_cast<int64_t>(task) * B;

    int64_t dst_base = static_cast<int64_t>(h) * hot_head_stride +
                       static_cast<int64_t>(dst_s) * hot_slot_stride;
    F* dst_k_base = hot_k + dst_base;
    F* dst_v_base = hot_v + dst_base;

    int warp_id = static_cast<int>(threadIdx.x) >> 5;
    int lane = static_cast<int>(threadIdx.x) & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_token_from_wht_int4_warp<F, D_CONST>(
            src_k + static_cast<int64_t>(tok) * D_HALF,
            src_v + static_cast<int64_t>(tok) * D_HALF,
            sk_ptr[tok],
            sv_ptr[tok],
            wht_signs,
            dst_k_base + static_cast<int64_t>(tok) * hot_tok_stride,
            dst_v_base + static_cast<int64_t>(tok) * hot_tok_stride,
            lane
        );
    }
}

// ----------------------------------------------------------------------------
// 4. 1-Launch Block-Boundary Flush (INT8) + Ring Copy + Zero + Seal + Rebind
//    Supports BOTH static eager mode (d_seq_len_ptr == nullptr) AND CUDA-graph
//    dynamic mode (d_seq_len_ptr != nullptr: early-exits when pos == 0 or pos % B != 0).
// ----------------------------------------------------------------------------
// Grid: (H_kv), Block: 256 (8 warps)
template <typename F>
__global__ void flush_rotate_zero_seal_rebind_kernel(
    F* __restrict__ hot_k,
    F* __restrict__ hot_v,
    int8_t* __restrict__ cpu_k_dev,           // [H_kv, cpu_M, B, D]
    int8_t* __restrict__ cpu_v_dev,           // [H_kv, cpu_M, B, D]
    float* __restrict__ cpu_k_scale_dev,      // [H_kv, cpu_M, B]
    float* __restrict__ cpu_v_scale_dev,      // [H_kv, cpu_M, B]
    int32_t* __restrict__ gpu_to_cpu,         // [H_kv, W]
    int32_t* __restrict__ cpu_to_gpu,         // [H_kv, M]
    int64_t* __restrict__ last_selected_step, // [H_kv, W]
    const float* __restrict__ tail_k_min,     // [H_kv, D]
    const float* __restrict__ tail_k_max,     // [H_kv, D]
    int8_t* __restrict__ idx_k_min,           // [H_kv, M, D]
    int8_t* __restrict__ idx_k_max,           // [H_kv, M, D]
    float* __restrict__ idx_k_min_scale,      // [H_kv, M]
    float* __restrict__ idx_k_max_scale,      // [H_kv, M]
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int32_t B,
    int32_t D,
    int32_t max_seq_len,
    int32_t sink_blocks,
    int32_t local_blocks,
    int32_t lstart,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int32_t prev_slot,
    int32_t prev_blk,
    int32_t cpu_M,
    int32_t cpu_dst_blk,
    int32_t ring_slot,
    int32_t new_slot,
    int32_t new_blk,
    int64_t step,
    const int32_t* __restrict__ d_seq_len_ptr,
    const int64_t* __restrict__ d_step_ptr,
    uint64_t retrieval_head_mask,
    int32_t local_only_blocks
) {
    int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    const bool is_ret = is_retrieval_head(retrieval_head_mask, h);
    const int32_t head_local_blocks = is_ret ? local_blocks : local_only_blocks;
    const int32_t head_lstart = is_ret ? lstart : (W - head_local_blocks);

    if (d_seq_len_ptr != nullptr) {
        int32_t pos = *d_seq_len_ptr;
        if (pos <= 0 || pos >= max_seq_len) return;
        int32_t dyn_blk = pos / B;
        if (pos != dyn_blk * B) return;
        new_blk = dyn_blk;
        prev_blk = dyn_blk - 1;
        new_slot = (new_blk < sink_blocks) ? new_blk : (W - 1);
        if (prev_blk < sink_blocks) {
            prev_slot = prev_blk;
            ring_slot = -1;
        } else {
            prev_slot = W - 1;
            ring_slot = (head_local_blocks > 1)
                ? (head_lstart + ((prev_blk - sink_blocks) % (head_local_blocks - 1)))
                : -1;
        }
        cpu_dst_blk = prev_blk;
        if (d_step_ptr != nullptr) step = *d_step_ptr;
    } else if (!is_ret && ring_slot >= 0 && prev_blk >= sink_blocks) {
        ring_slot = (head_local_blocks > 1)
            ? (head_lstart + ((prev_blk - sink_blocks) % (head_local_blocks - 1)))
            : -1;
    }

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int64_t block_elems = static_cast<int64_t>(B) * D;
    int64_t head_base = static_cast<int64_t>(h) * hot_head_stride;

    // Step 1: Flush prev_slot -> pinned host INT8 KV (UVA) or GPU flush staging (non-UVA)
    //         Always flushed for EVERY head so truncate, continuation prefill, and OKVS1 stay lossless.
    if (prev_slot >= 0 && prev_slot < W && prev_blk >= 0 && prev_blk < M &&
        cpu_dst_blk >= 0 && cpu_dst_blk < cpu_M) {
        int64_t src_base = head_base + static_cast<int64_t>(prev_slot) * hot_slot_stride;
        int64_t dst_blk_idx = static_cast<int64_t>(h) * cpu_M + cpu_dst_blk;
        int8_t* dst_k = cpu_k_dev + dst_blk_idx * block_elems;
        int8_t* dst_v = cpu_v_dev + dst_blk_idx * block_elems;
        float* sk_ptr = cpu_k_scale_dev + dst_blk_idx * B;
        float* sv_ptr = cpu_v_scale_dev + dst_blk_idx * B;

        for (int32_t t = warp_id; t < B; t += 8) {
            const F* tk = hot_k + src_base + static_cast<int64_t>(t) * hot_tok_stride;
            const F* tv = hot_v + src_base + static_cast<int64_t>(t) * hot_tok_stride;
            quantize_token_to_int8_warp<F>(
                tk, tv,
                dst_k + static_cast<int64_t>(t) * D,
                dst_v + static_cast<int64_t>(t) * D,
                sk_ptr + t,
                sv_ptr + t,
                D, lane
            );
        }
    }

    // Step 2: Copy prev_slot -> ring_slot (if rotating into local ring)
    if (ring_slot >= 0 && ring_slot < W &&
        prev_slot >= 0 && prev_slot < W &&
        ring_slot != prev_slot) {
        int64_t src_base = head_base + static_cast<int64_t>(prev_slot) * hot_slot_stride;
        int64_t dst_base = head_base + static_cast<int64_t>(ring_slot) * hot_slot_stride;
        for (int64_t idx = tid; idx < block_elems; idx += 256) {
            int64_t t = idx / D;
            int64_t d = idx - t * D;
            int64_t off = t * hot_tok_stride + d;
            hot_k[dst_base + off] = hot_k[src_base + off];
            hot_v[dst_base + off] = hot_v[src_base + off];
        }
    }

    // Wait for all reads of prev_slot to finish before zeroing new_slot (often prev_slot == new_slot!)
    __syncthreads();

    // Step 3: Zero new_slot
    if (new_slot >= 0 && new_slot < W) {
        int64_t dst_base = head_base + static_cast<int64_t>(new_slot) * hot_slot_stride;
        F zf = from_f32<F>(0.0f);
        for (int64_t idx = tid; idx < block_elems; idx += 256) {
            int64_t t = idx / D;
            int64_t d = idx - t * D;
            int64_t off = t * hot_tok_stride + d;
            hot_k[dst_base + off] = zf;
            hot_v[dst_base + off] = zf;
        }
    }

    // Step 4: Seal completed open-tail exact FP32 extrema into INT8 Quest index
    //         Sealed for every head so OKVS1 checkpoints remain portable across head-group masks.
    if (prev_blk >= 0 && prev_blk < M && tail_k_min != nullptr && idx_k_min != nullptr) {
        int64_t blk_idx = static_cast<int64_t>(h) * M + prev_blk;
        seal_int8_index_one_head(
            tail_k_min + static_cast<int64_t>(h) * D,
            tail_k_max + static_cast<int64_t>(h) * D,
            idx_k_min + blk_idx * D,
            idx_k_max + blk_idx * D,
            idx_k_min_scale + blk_idx,
            idx_k_max_scale + blk_idx,
            D, warp_id, lane
        );
    }

    // Step 5: In-place page-table rebind (ring slot first, then new open slot)
    if (tid == 0) {
        int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
        int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
        int64_t* lrs = last_selected_step + static_cast<int64_t>(h) * W;
        if (ring_slot >= 0 && ring_slot < W && prev_blk >= 0 && prev_blk < M) {
            rebind_slot_one_head(g2c, c2g, W, M, ring_slot, prev_blk);
            lrs[ring_slot] = step;
        }
        if (new_slot >= 0 && new_slot < W && new_blk >= 0 && new_blk < M) {
            rebind_slot_one_head(g2c, c2g, W, M, new_slot, new_blk);
            lrs[new_slot] = step;
        }
    }
}

// ----------------------------------------------------------------------------
// 4a-wht. 1-Launch Block-Boundary Flush (WHT-INT4) + Ring Copy + Zero + Quest Seal + Rebind
// ----------------------------------------------------------------------------
template <typename F, int D_CONST>
__global__ void flush_rotate_zero_seal_quest_wht_int4_kernel(
    F* __restrict__ hot_k,
    F* __restrict__ hot_v,
    int8_t* __restrict__ cpu_k_dev,           // [H_kv, cpu_M, B, D_CONST/2]
    int8_t* __restrict__ cpu_v_dev,           // [H_kv, cpu_M, B, D_CONST/2]
    float* __restrict__ cpu_k_scale_dev,      // [H_kv, cpu_M, B]
    float* __restrict__ cpu_v_scale_dev,      // [H_kv, cpu_M, B]
    const float* __restrict__ wht_signs,      // [D_CONST]
    int32_t* __restrict__ gpu_to_cpu,         // [H_kv, W]
    int32_t* __restrict__ cpu_to_gpu,         // [H_kv, M]
    int64_t* __restrict__ last_selected_step, // [H_kv, W]
    const float* __restrict__ tail_k_min,     // [H_kv, D_CONST]
    const float* __restrict__ tail_k_max,     // [H_kv, D_CONST]
    int8_t* __restrict__ idx_k_min,           // [H_kv, M, D_CONST]
    int8_t* __restrict__ idx_k_max,           // [H_kv, M, D_CONST]
    float* __restrict__ idx_k_min_scale,      // [H_kv, M]
    float* __restrict__ idx_k_max_scale,      // [H_kv, M]
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int32_t B,
    int32_t max_seq_len,
    int32_t sink_blocks,
    int32_t local_blocks,
    int32_t lstart,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int32_t prev_slot,
    int32_t prev_blk,
    int32_t cpu_M,
    int32_t cpu_dst_blk,
    int32_t ring_slot,
    int32_t new_slot,
    int32_t new_blk,
    int64_t step,
    const int32_t* __restrict__ d_seq_len_ptr,
    const int64_t* __restrict__ d_step_ptr,
    uint64_t retrieval_head_mask,
    int32_t local_only_blocks
) {
    int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    const bool is_ret = is_retrieval_head(retrieval_head_mask, h);
    const int32_t head_local_blocks = is_ret ? local_blocks : local_only_blocks;
    const int32_t head_lstart = is_ret ? lstart : (W - head_local_blocks);

    if (d_seq_len_ptr != nullptr) {
        int32_t pos = *d_seq_len_ptr;
        if (pos <= 0 || pos >= max_seq_len) return;
        int32_t dyn_blk = pos / B;
        if (pos != dyn_blk * B) return;
        new_blk = dyn_blk;
        prev_blk = dyn_blk - 1;
        new_slot = (new_blk < sink_blocks) ? new_blk : (W - 1);
        if (prev_blk < sink_blocks) {
            prev_slot = prev_blk;
            ring_slot = -1;
        } else {
            prev_slot = W - 1;
            ring_slot = (head_local_blocks > 1)
                ? (head_lstart + ((prev_blk - sink_blocks) % (head_local_blocks - 1)))
                : -1;
        }
        cpu_dst_blk = prev_blk;
        if (d_step_ptr != nullptr) step = *d_step_ptr;
    } else if (!is_ret && ring_slot >= 0 && prev_blk >= sink_blocks) {
        ring_slot = (head_local_blocks > 1)
            ? (head_lstart + ((prev_blk - sink_blocks) % (head_local_blocks - 1)))
            : -1;
    }

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    constexpr int32_t D_HALF = D_CONST / 2;
    int64_t block_elems = static_cast<int64_t>(B) * D_CONST;
    int64_t block_bytes = static_cast<int64_t>(B) * D_HALF;
    int64_t head_base = static_cast<int64_t>(h) * hot_head_stride;

    // Step 1: Flush prev_slot -> pinned host WHT-INT4 KV (UVA) or GPU flush staging (non-UVA)
    //         Always flushed for EVERY head so truncate, continuation prefill, and OKVS1 stay lossless.
    if (prev_slot >= 0 && prev_slot < W && prev_blk >= 0 && prev_blk < M &&
        cpu_dst_blk >= 0 && cpu_dst_blk < cpu_M) {
        int64_t src_base = head_base + static_cast<int64_t>(prev_slot) * hot_slot_stride;
        int64_t dst_blk_idx = static_cast<int64_t>(h) * cpu_M + cpu_dst_blk;
        uint8_t* dst_k = reinterpret_cast<uint8_t*>(cpu_k_dev) + dst_blk_idx * block_bytes;
        uint8_t* dst_v = reinterpret_cast<uint8_t*>(cpu_v_dev) + dst_blk_idx * block_bytes;
        float* sk_ptr = cpu_k_scale_dev + dst_blk_idx * B;
        float* sv_ptr = cpu_v_scale_dev + dst_blk_idx * B;

        for (int32_t t = warp_id; t < B; t += 8) {
            const F* tk = hot_k + src_base + static_cast<int64_t>(t) * hot_tok_stride;
            const F* tv = hot_v + src_base + static_cast<int64_t>(t) * hot_tok_stride;
            quantize_token_to_wht_int4_warp<F, D_CONST>(
                tk, tv, wht_signs,
                dst_k + static_cast<int64_t>(t) * D_HALF,
                dst_v + static_cast<int64_t>(t) * D_HALF,
                sk_ptr + t,
                sv_ptr + t,
                lane
            );
        }
    }

    // Step 2: Copy prev_slot -> ring_slot (if rotating into local ring)
    if (ring_slot >= 0 && ring_slot < W &&
        prev_slot >= 0 && prev_slot < W &&
        ring_slot != prev_slot) {
        int64_t src_base = head_base + static_cast<int64_t>(prev_slot) * hot_slot_stride;
        int64_t dst_base = head_base + static_cast<int64_t>(ring_slot) * hot_slot_stride;
        for (int64_t idx = tid; idx < block_elems; idx += 256) {
            int64_t t = idx / D_CONST;
            int64_t d = idx - t * D_CONST;
            int64_t off = t * hot_tok_stride + d;
            hot_k[dst_base + off] = hot_k[src_base + off];
            hot_v[dst_base + off] = hot_v[src_base + off];
        }
    }

    __syncthreads();

    // Step 3: Zero new_slot
    if (new_slot >= 0 && new_slot < W) {
        int64_t dst_base = head_base + static_cast<int64_t>(new_slot) * hot_slot_stride;
        F zf = from_f32<F>(0.0f);
        for (int64_t idx = tid; idx < block_elems; idx += 256) {
            int64_t t = idx / D_CONST;
            int64_t d = idx - t * D_CONST;
            int64_t off = t * hot_tok_stride + d;
            hot_k[dst_base + off] = zf;
            hot_v[dst_base + off] = zf;
        }
    }

    // Step 4: Seal completed open-tail exact FP32 extrema into INT8 Quest index
    //         Sealed for every head so OKVS1 checkpoints remain portable across head-group masks.
    if (prev_blk >= 0 && prev_blk < M && tail_k_min != nullptr && idx_k_min != nullptr) {
        int64_t blk_idx = static_cast<int64_t>(h) * M + prev_blk;
        seal_int8_index_one_head(
            tail_k_min + static_cast<int64_t>(h) * D_CONST,
            tail_k_max + static_cast<int64_t>(h) * D_CONST,
            idx_k_min + blk_idx * D_CONST,
            idx_k_max + blk_idx * D_CONST,
            idx_k_min_scale + blk_idx,
            idx_k_max_scale + blk_idx,
            D_CONST, warp_id, lane
        );
    }

    // Step 5: In-place page-table rebind (ring slot first, then new open slot)
    if (tid == 0) {
        int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
        int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
        int64_t* lrs = last_selected_step + static_cast<int64_t>(h) * W;
        if (ring_slot >= 0 && ring_slot < W && prev_blk >= 0 && prev_blk < M) {
            rebind_slot_one_head(g2c, c2g, W, M, ring_slot, prev_blk);
            lrs[ring_slot] = step;
        }
        if (new_slot >= 0 && new_slot < W && new_blk >= 0 && new_blk < M) {
            rebind_slot_one_head(g2c, c2g, W, M, new_slot, new_blk);
            lrs[new_slot] = step;
        }
    }
}

// ----------------------------------------------------------------------------
// 4b. 1-Launch Block-Boundary Flush (INT8 or WHT-INT4) + Ring Copy + SphereIndex Seal + Zero + Rebind
//     CRITICAL: SphereIndex sealing reads hot_k[prev_slot] BEFORE __syncthreads()
//     and BEFORE zeroing new_slot (since prev_slot == new_slot == tail_slot!).
// ----------------------------------------------------------------------------
// Grid: (H_kv), Block: 256 (8 warps)
template <typename F, int D_CONST, bool HOST_WHT_INT4 = false>
__global__ void flush_rotate_zero_seal_sphere_kernel(
    F* __restrict__ hot_k,
    F* __restrict__ hot_v,
    int8_t* __restrict__ cpu_k_dev,           // [H_kv, cpu_M, B, host_kv_dim]
    int8_t* __restrict__ cpu_v_dev,           // [H_kv, cpu_M, B, host_kv_dim]
    float* __restrict__ cpu_k_scale_dev,      // [H_kv, cpu_M, B]
    float* __restrict__ cpu_v_scale_dev,      // [H_kv, cpu_M, B]
    int32_t* __restrict__ gpu_to_cpu,         // [H_kv, W]
    int32_t* __restrict__ cpu_to_gpu,         // [H_kv, M]
    int64_t* __restrict__ last_selected_step, // [H_kv, W]
    const float* __restrict__ wht_signs,      // [D_CONST]
    uint8_t* __restrict__ sphere_packed,      // [H_kv, M, D_CONST/2]
    float* __restrict__ sphere_scale,         // [H_kv, M]
    __half* __restrict__ sphere_radii,        // [H_kv, M, 2]
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int32_t B,
    int32_t rope_dim,
    int32_t max_seq_len,
    int32_t sink_blocks,
    int32_t local_blocks,
    int32_t lstart,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int32_t prev_slot,
    int32_t prev_blk,
    int32_t cpu_M,
    int32_t cpu_dst_blk,
    int32_t ring_slot,
    int32_t new_slot,
    int32_t new_blk,
    int64_t step,
    const int32_t* __restrict__ d_seq_len_ptr,
    const int64_t* __restrict__ d_step_ptr,
    uint64_t retrieval_head_mask,
    int32_t local_only_blocks
) {
    int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    const bool is_ret = is_retrieval_head(retrieval_head_mask, h);
    const int32_t head_local_blocks = is_ret ? local_blocks : local_only_blocks;
    const int32_t head_lstart = is_ret ? lstart : (W - head_local_blocks);

    if (d_seq_len_ptr != nullptr) {
        int32_t pos = *d_seq_len_ptr;
        if (pos <= 0 || pos >= max_seq_len) return;
        int32_t dyn_blk = pos / B;
        if (pos != dyn_blk * B) return;
        new_blk = dyn_blk;
        prev_blk = dyn_blk - 1;
        new_slot = (new_blk < sink_blocks) ? new_blk : (W - 1);
        if (prev_blk < sink_blocks) {
            prev_slot = prev_blk;
            ring_slot = -1;
        } else {
            prev_slot = W - 1;
            ring_slot = (head_local_blocks > 1)
                ? (head_lstart + ((prev_blk - sink_blocks) % (head_local_blocks - 1)))
                : -1;
        }
        cpu_dst_blk = prev_blk;
        if (d_step_ptr != nullptr) step = *d_step_ptr;
    } else if (!is_ret && ring_slot >= 0 && prev_blk >= sink_blocks) {
        ring_slot = (head_local_blocks > 1)
            ? (head_lstart + ((prev_blk - sink_blocks) % (head_local_blocks - 1)))
            : -1;
    }

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int64_t block_elems = static_cast<int64_t>(B) * D_CONST;
    int64_t head_base = static_cast<int64_t>(h) * hot_head_stride;

    // Step 1: Flush prev_slot -> pinned host KV (INT8 or WHT-INT4) or GPU flush staging (non-UVA)
    //         Always flushed for EVERY head so truncate, continuation prefill, and OKVS1 stay lossless.
    if (prev_slot >= 0 && prev_slot < W && prev_blk >= 0 && prev_blk < M &&
        cpu_dst_blk >= 0 && cpu_dst_blk < cpu_M) {
        int64_t src_base = head_base + static_cast<int64_t>(prev_slot) * hot_slot_stride;
        int64_t dst_blk_idx = static_cast<int64_t>(h) * cpu_M + cpu_dst_blk;
        float* sk_ptr = cpu_k_scale_dev + dst_blk_idx * B;
        float* sv_ptr = cpu_v_scale_dev + dst_blk_idx * B;

        if constexpr (HOST_WHT_INT4) {
            constexpr int32_t D_HALF = D_CONST / 2;
            int64_t block_bytes = static_cast<int64_t>(B) * D_HALF;
            uint8_t* dst_k = reinterpret_cast<uint8_t*>(cpu_k_dev) + dst_blk_idx * block_bytes;
            uint8_t* dst_v = reinterpret_cast<uint8_t*>(cpu_v_dev) + dst_blk_idx * block_bytes;
            for (int32_t t = warp_id; t < B; t += 8) {
                const F* tk = hot_k + src_base + static_cast<int64_t>(t) * hot_tok_stride;
                const F* tv = hot_v + src_base + static_cast<int64_t>(t) * hot_tok_stride;
                quantize_token_to_wht_int4_warp<F, D_CONST>(
                    tk, tv, wht_signs,
                    dst_k + static_cast<int64_t>(t) * D_HALF,
                    dst_v + static_cast<int64_t>(t) * D_HALF,
                    sk_ptr + t,
                    sv_ptr + t,
                    lane
                );
            }
        } else {
            int8_t* dst_k = cpu_k_dev + dst_blk_idx * block_elems;
            int8_t* dst_v = cpu_v_dev + dst_blk_idx * block_elems;
            for (int32_t t = warp_id; t < B; t += 8) {
                const F* tk = hot_k + src_base + static_cast<int64_t>(t) * hot_tok_stride;
                const F* tv = hot_v + src_base + static_cast<int64_t>(t) * hot_tok_stride;
                quantize_token_to_int8_warp<F>(
                    tk, tv,
                    dst_k + static_cast<int64_t>(t) * D_CONST,
                    dst_v + static_cast<int64_t>(t) * D_CONST,
                    sk_ptr + t,
                    sv_ptr + t,
                    D_CONST, lane
                );
            }
        }
    }

    // Step 2: Copy prev_slot -> ring_slot (if rotating into local ring)
    if (ring_slot >= 0 && ring_slot < W &&
        prev_slot >= 0 && prev_slot < W &&
        ring_slot != prev_slot) {
        int64_t src_base = head_base + static_cast<int64_t>(prev_slot) * hot_slot_stride;
        int64_t dst_base = head_base + static_cast<int64_t>(ring_slot) * hot_slot_stride;
        for (int64_t idx = tid; idx < block_elems; idx += 256) {
            int64_t t = idx / D_CONST;
            int64_t d = idx - t * D_CONST;
            int64_t off = t * hot_tok_stride + d;
            hot_k[dst_base + off] = hot_k[src_base + off];
            hot_v[dst_base + off] = hot_v[src_base + off];
        }
    }

    // Step 3: Seal completed prev_slot directly into SphereIndex INT4 WHT (BEFORE zeroing new_slot!)
    //         Sealed for every head so OKVS1 checkpoints remain portable across head-group masks.
    if (warp_id == 0 && prev_slot >= 0 && prev_slot < W && prev_blk >= 0 && prev_blk < M) {
        int64_t src_base = head_base + static_cast<int64_t>(prev_slot) * hot_slot_stride;
        int64_t blk_idx = static_cast<int64_t>(h) * M + prev_blk;
        sphere_seal_one_block_strided_warp<F, D_CONST>(
            hot_k + src_base,
            hot_tok_stride,
            wht_signs,
            B,
            rope_dim,
            sphere_packed + blk_idx * (D_CONST / 2),
            sphere_scale + blk_idx,
            sphere_radii + blk_idx * 2,
            lane
        );
    }

    // Wait for ALL reads of prev_slot (Steps 1, 2, AND 3) before zeroing new_slot!
    __syncthreads();

    // Step 4: Zero new_slot
    if (new_slot >= 0 && new_slot < W) {
        int64_t dst_base = head_base + static_cast<int64_t>(new_slot) * hot_slot_stride;
        F zf = from_f32<F>(0.0f);
        for (int64_t idx = tid; idx < block_elems; idx += 256) {
            int64_t t = idx / D_CONST;
            int64_t d = idx - t * D_CONST;
            int64_t off = t * hot_tok_stride + d;
            hot_k[dst_base + off] = zf;
            hot_v[dst_base + off] = zf;
        }
    }

    // Step 5: In-place page-table rebind (ring slot first, then new open slot)
    if (tid == 0) {
        int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
        int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
        int64_t* lrs = last_selected_step + static_cast<int64_t>(h) * W;
        if (ring_slot >= 0 && ring_slot < W && prev_blk >= 0 && prev_blk < M) {
            rebind_slot_one_head(g2c, c2g, W, M, ring_slot, prev_blk);
            lrs[ring_slot] = step;
        }
        if (new_slot >= 0 && new_slot < W && new_blk >= 0 && new_blk < M) {
            rebind_slot_one_head(g2c, c2g, W, M, new_slot, new_blk);
            lrs[new_slot] = step;
        }
    }
}

// ----------------------------------------------------------------------------
// 5. Single-Token Decode Append + Optional Exact FP32 Open-Tail Extrema Update
//    Supports IN_T in {HOT_T, float} (native llama.cpp F32 k_cur / v_cur).
//    When tail_k_min == nullptr (SphereIndex), skips tail extrema tracking.
// ----------------------------------------------------------------------------
template <typename HOT_T, typename IN_T>
__global__ void append_decode_token_kernel(
    HOT_T* __restrict__ hot_k,
    HOT_T* __restrict__ hot_v,
    float* __restrict__ tail_k_min,           // [H_kv, D] or nullptr (SphereIndex)
    float* __restrict__ tail_k_max,           // [H_kv, D] or nullptr (SphereIndex)
    int32_t* __restrict__ gpu_to_cpu,         // [H_kv, W]
    int32_t* __restrict__ cpu_to_gpu,         // [H_kv, M]
    int64_t* __restrict__ last_selected_step, // [H_kv, W]
    const IN_T* __restrict__ k_new,           // [H_kv, D]
    const IN_T* __restrict__ v_new,           // [H_kv, D]
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int32_t D,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int32_t blk,
    int32_t off,
    int32_t dst_slot,
    int64_t step
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(H_kv) * D;
    if (idx >= total) return;

    int32_t h = static_cast<int32_t>(idx / D);
    int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(h) * D);

    IN_T kin = k_new[idx];
    IN_T vin = v_new[idx];
    HOT_T kv = convert_elem<HOT_T, IN_T>(kin);
    HOT_T vv = convert_elem<HOT_T, IN_T>(vin);
    int64_t dst_idx = static_cast<int64_t>(h) * hot_head_stride +
                      static_cast<int64_t>(dst_slot) * hot_slot_stride +
                      static_cast<int64_t>(off) * hot_tok_stride + d;
    hot_k[dst_idx] = kv;
    hot_v[dst_idx] = vv;

    if (off == 0) {
        if (tail_k_min != nullptr) {
            float f_new = to_f32(kv);
            tail_k_min[idx] = f_new;
            tail_k_max[idx] = f_new;
        }
        if (d == 0) {
            int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
            int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
            rebind_slot_one_head(g2c, c2g, W, M, dst_slot, blk);
            last_selected_step[static_cast<int64_t>(h) * W + dst_slot] = step;
        }
    } else if (tail_k_min != nullptr) {
        float f_new = to_f32(kv);
        tail_k_min[idx] = fminf(tail_k_min[idx], f_new);
        tail_k_max[idx] = fmaxf(tail_k_max[idx], f_new);
    }
}

// Single-CTA CUDA-graph-safe decode append: reads `*d_seq_len` and `*d_step`,
// writes hot_k/hot_v (+ optional Quest tail extrema), rebinds on off == 0,
// and advances `*d_seq_len = pos + 1` after __syncthreads() with zero cross-CTA races.
// Grid: (1), Block: (256)
template <typename HOT_T, typename IN_T>
__global__ void append_decode_token_dynamic_kernel(
    HOT_T* __restrict__ hot_k,
    HOT_T* __restrict__ hot_v,
    float* __restrict__ tail_k_min,           // [H_kv, D] or nullptr
    float* __restrict__ tail_k_max,           // [H_kv, D] or nullptr
    int32_t* __restrict__ gpu_to_cpu,         // [H_kv, W]
    int32_t* __restrict__ cpu_to_gpu,         // [H_kv, M]
    int64_t* __restrict__ last_selected_step, // [H_kv, W]
    const IN_T* __restrict__ k_new,           // [H_kv, D]
    const IN_T* __restrict__ v_new,           // [H_kv, D]
    int32_t* __restrict__ d_seq_len,          // [1] read pos, write pos + 1
    const int64_t* __restrict__ d_step,       // [1] read step
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int32_t B,
    int32_t D,
    int32_t max_seq_len,
    int32_t sink_blocks,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride
) {
    int32_t pos = *d_seq_len;
    if (pos < 0 || pos >= max_seq_len) return;
    int64_t step = (d_step != nullptr) ? (*d_step) : 0;

    int32_t blk = pos / B;
    int32_t off = pos - blk * B;
    int32_t dst_slot = (blk < sink_blocks) ? blk : (W - 1);
    int64_t total = static_cast<int64_t>(H_kv) * D;

    for (int64_t idx = static_cast<int64_t>(threadIdx.x); idx < total; idx += static_cast<int64_t>(blockDim.x)) {
        int32_t h = static_cast<int32_t>(idx / D);
        int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(h) * D);

        HOT_T kv = convert_elem<HOT_T, IN_T>(k_new[idx]);
        HOT_T vv = convert_elem<HOT_T, IN_T>(v_new[idx]);
        int64_t dst_idx = static_cast<int64_t>(h) * hot_head_stride +
                          static_cast<int64_t>(dst_slot) * hot_slot_stride +
                          static_cast<int64_t>(off) * hot_tok_stride + d;
        hot_k[dst_idx] = kv;
        hot_v[dst_idx] = vv;

        if (off == 0) {
            if (tail_k_min != nullptr) {
                float f_new = to_f32(kv);
                tail_k_min[idx] = f_new;
                tail_k_max[idx] = f_new;
            }
            if (d == 0) {
                int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
                int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
                rebind_slot_one_head(g2c, c2g, W, M, dst_slot, blk);
                last_selected_step[static_cast<int64_t>(h) * W + dst_slot] = step;
            }
        } else if (tail_k_min != nullptr) {
            float f_new = to_f32(kv);
            tail_k_min[idx] = fminf(tail_k_min[idx], f_new);
            tail_k_max[idx] = fmaxf(tail_k_max[idx], f_new);
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        *d_seq_len = pos + 1;
    }
}

// ----------------------------------------------------------------------------
// 5b. Shared-KV Tail Layer Kernels (Gemma 4 E2B/E4B, Gemma 3n):
//     Shared layers alias the owner's host cold pool & block index while
//     maintaining their own GPU hot slab and independent sparse selection.
// ----------------------------------------------------------------------------
// Grid: (H_kv), Block: 256 — Ring rotate + zero new_slot + page-table rebind
// WITHOUT flushing to host or sealing index (already done by owner layer).
template <typename F>
__global__ void rotate_zero_rebind_shared_kernel(
    F* __restrict__ hot_k,
    F* __restrict__ hot_v,
    int32_t* __restrict__ gpu_to_cpu,         // [H_kv, W]
    int32_t* __restrict__ cpu_to_gpu,         // [H_kv, M]
    int64_t* __restrict__ last_selected_step, // [H_kv, W]
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int32_t B,
    int32_t D,
    int32_t max_seq_len,
    int32_t sink_blocks,
    int32_t local_blocks,
    int32_t lstart,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int32_t prev_slot,
    int32_t prev_blk,
    int32_t ring_slot,
    int32_t new_slot,
    int32_t new_blk,
    int64_t step,
    const int32_t* __restrict__ d_seq_len_ptr,
    const int64_t* __restrict__ d_step_ptr,
    uint64_t retrieval_head_mask,
    int32_t local_only_blocks
) {
    int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    const bool is_ret = is_retrieval_head(retrieval_head_mask, h);
    const int32_t head_local_blocks = is_ret ? local_blocks : local_only_blocks;
    const int32_t head_lstart = is_ret ? lstart : (W - head_local_blocks);

    if (d_seq_len_ptr != nullptr) {
        int32_t pos = *d_seq_len_ptr;
        if (pos <= 0 || pos >= max_seq_len) return;
        int32_t dyn_blk = pos / B;
        if (pos != dyn_blk * B) return;
        new_blk = dyn_blk;
        prev_blk = dyn_blk - 1;
        new_slot = (new_blk < sink_blocks) ? new_blk : (W - 1);
        if (prev_blk < sink_blocks) {
            prev_slot = prev_blk;
            ring_slot = -1;
        } else {
            prev_slot = W - 1;
            ring_slot = (head_local_blocks > 1)
                ? (head_lstart + ((prev_blk - sink_blocks) % (head_local_blocks - 1)))
                : -1;
        }
        if (d_step_ptr != nullptr) step = *d_step_ptr;
    } else if (!is_ret && ring_slot >= 0 && prev_blk >= sink_blocks) {
        ring_slot = (head_local_blocks > 1)
            ? (head_lstart + ((prev_blk - sink_blocks) % (head_local_blocks - 1)))
            : -1;
    }

    int tid = threadIdx.x;
    int64_t block_elems = static_cast<int64_t>(B) * D;
    int64_t head_base = static_cast<int64_t>(h) * hot_head_stride;

    // Copy prev_slot -> ring_slot (if rotating into local ring)
    if (ring_slot >= 0 && ring_slot < W &&
        prev_slot >= 0 && prev_slot < W &&
        ring_slot != prev_slot) {
        int64_t src_base = head_base + static_cast<int64_t>(prev_slot) * hot_slot_stride;
        int64_t dst_base = head_base + static_cast<int64_t>(ring_slot) * hot_slot_stride;
        for (int64_t idx = tid; idx < block_elems; idx += 256) {
            int64_t t = idx / D;
            int64_t d = idx - t * D;
            int64_t off = t * hot_tok_stride + d;
            hot_k[dst_base + off] = hot_k[src_base + off];
            hot_v[dst_base + off] = hot_v[src_base + off];
        }
    }

    __syncthreads();

    // Zero new_slot
    if (new_slot >= 0 && new_slot < W) {
        int64_t dst_base = head_base + static_cast<int64_t>(new_slot) * hot_slot_stride;
        F zf = from_f32<F>(0.0f);
        for (int64_t idx = tid; idx < block_elems; idx += 256) {
            int64_t t = idx / D;
            int64_t d = idx - t * D;
            int64_t off = t * hot_tok_stride + d;
            hot_k[dst_base + off] = zf;
            hot_v[dst_base + off] = zf;
        }
    }

    // In-place page-table rebind
    if (tid == 0) {
        int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
        int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
        int64_t* lrs = last_selected_step + static_cast<int64_t>(h) * W;
        if (ring_slot >= 0 && ring_slot < W && prev_blk >= 0 && prev_blk < M) {
            rebind_slot_one_head(g2c, c2g, W, M, ring_slot, prev_blk);
            lrs[ring_slot] = step;
        }
        if (new_slot >= 0 && new_slot < W && new_blk >= 0 && new_blk < M) {
            rebind_slot_one_head(g2c, c2g, W, M, new_slot, new_blk);
            lrs[new_slot] = step;
        }
    }
}

// Copy single newly appended decode token from owner's hot_k/hot_v into shared layer's hot_k/hot_v.
template <typename HOT_T>
__global__ void append_decode_token_shared_kernel(
    HOT_T* __restrict__ hot_k,
    HOT_T* __restrict__ hot_v,
    const HOT_T* __restrict__ src_hot_k,
    const HOT_T* __restrict__ src_hot_v,
    int32_t* __restrict__ gpu_to_cpu,
    int32_t* __restrict__ cpu_to_gpu,
    int64_t* __restrict__ last_selected_step,
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int32_t D,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int32_t blk,
    int32_t off,
    int32_t dst_slot,
    int64_t step
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(H_kv) * D;
    if (idx >= total) return;

    int32_t h = static_cast<int32_t>(idx / D);
    int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(h) * D);

    int64_t elem_off = static_cast<int64_t>(h) * hot_head_stride +
                       static_cast<int64_t>(dst_slot) * hot_slot_stride +
                       static_cast<int64_t>(off) * hot_tok_stride + d;
    hot_k[elem_off] = src_hot_k[elem_off];
    hot_v[elem_off] = src_hot_v[elem_off];

    if (off == 0 && d == 0) {
        int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
        int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
        rebind_slot_one_head(g2c, c2g, W, M, dst_slot, blk);
        last_selected_step[static_cast<int64_t>(h) * W + dst_slot] = step;
    }
}

// Single-CTA CUDA-graph-safe shared-layer decode append: mirrors owner's token at `dst_slot, off`
// and advances `*d_seq_len = pos + 1` after __syncthreads().
template <typename HOT_T>
__global__ void append_decode_token_shared_dynamic_kernel(
    HOT_T* __restrict__ hot_k,
    HOT_T* __restrict__ hot_v,
    const HOT_T* __restrict__ src_hot_k,
    const HOT_T* __restrict__ src_hot_v,
    int32_t* __restrict__ gpu_to_cpu,
    int32_t* __restrict__ cpu_to_gpu,
    int64_t* __restrict__ last_selected_step,
    int32_t* __restrict__ d_seq_len,
    const int64_t* __restrict__ d_step,
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int32_t B,
    int32_t D,
    int32_t max_seq_len,
    int32_t sink_blocks,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride
) {
    int32_t pos = *d_seq_len;
    if (pos < 0 || pos >= max_seq_len) return;
    int64_t step = (d_step != nullptr) ? (*d_step) : 0;

    int32_t blk = pos / B;
    int32_t off = pos - blk * B;
    int32_t dst_slot = (blk < sink_blocks) ? blk : (W - 1);
    int64_t total = static_cast<int64_t>(H_kv) * D;

    for (int64_t idx = static_cast<int64_t>(threadIdx.x); idx < total; idx += static_cast<int64_t>(blockDim.x)) {
        int32_t h = static_cast<int32_t>(idx / D);
        int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(h) * D);

        int64_t elem_off = static_cast<int64_t>(h) * hot_head_stride +
                           static_cast<int64_t>(dst_slot) * hot_slot_stride +
                           static_cast<int64_t>(off) * hot_tok_stride + d;
        hot_k[elem_off] = src_hot_k[elem_off];
        hot_v[elem_off] = src_hot_v[elem_off];

        if (off == 0 && d == 0) {
            int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
            int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
            rebind_slot_one_head(g2c, c2g, W, M, dst_slot, blk);
            last_selected_step[static_cast<int64_t>(h) * W + dst_slot] = step;
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        *d_seq_len = pos + 1;
    }
}

// ----------------------------------------------------------------------------
// 6. Prefill Helpers: Partial Block Append, Full Block Quant+Index, Hot-Slab Sync
//    All support IN_T in {HOT_T, float} (native llama.cpp F32 prefill tensors).
// ----------------------------------------------------------------------------

template <typename HOT_T, typename IN_T>
__global__ void append_partial_block_kernel(
    HOT_T* __restrict__ hot_k,
    HOT_T* __restrict__ hot_v,
    float* __restrict__ tail_k_min,    // [H_kv, D]
    float* __restrict__ tail_k_max,    // [H_kv, D]
    int32_t* __restrict__ gpu_to_cpu,  // [H_kv, W]
    int32_t* __restrict__ cpu_to_gpu,  // [H_kv, M]
    int64_t* __restrict__ last_selected_step,
    const IN_T* __restrict__ k_in,
    const IN_T* __restrict__ v_in,
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int32_t B,
    int32_t D,
    int64_t in_head_stride,
    int64_t in_tok_stride,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int32_t in_tok_start,
    int32_t blk,
    int32_t off_start,
    int32_t count,
    int32_t dst_slot,
    bool zero_unused_tail,
    int64_t step
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(H_kv) * D;
    if (idx >= total) return;

    int32_t h = static_cast<int32_t>(idx / D);
    int32_t d = static_cast<int32_t>(idx - static_cast<int64_t>(h) * D);

    int64_t dst_base = static_cast<int64_t>(h) * hot_head_stride +
                       static_cast<int64_t>(dst_slot) * hot_slot_stride + d;
    int64_t in_base = static_cast<int64_t>(h) * in_head_stride + d;

    const bool track_tail = (tail_k_min != nullptr);
    float mn = (track_tail && off_start > 0) ? tail_k_min[idx] : INFINITY;
    float mx = (track_tail && off_start > 0) ? tail_k_max[idx] : -INFINITY;

    for (int32_t i = 0; i < count; ++i) {
        int64_t src_idx = in_base + static_cast<int64_t>(in_tok_start + i) * in_tok_stride;
        HOT_T kv = convert_elem<HOT_T, IN_T>(k_in[src_idx]);
        HOT_T vv = convert_elem<HOT_T, IN_T>(v_in[src_idx]);
        int64_t dst_idx = dst_base + static_cast<int64_t>(off_start + i) * hot_tok_stride;
        hot_k[dst_idx] = kv;
        hot_v[dst_idx] = vv;
        if (track_tail) {
            float fk = to_f32(kv);
            if (fk < mn) mn = fk;
            if (fk > mx) mx = fk;
        }
    }
    if (track_tail) {
        tail_k_min[idx] = mn;
        tail_k_max[idx] = mx;
    }

    if (zero_unused_tail) {
        HOT_T zf = from_f32<HOT_T>(0.0f);
        for (int32_t t = off_start + count; t < B; ++t) {
            int64_t dst_idx = dst_base + static_cast<int64_t>(t) * hot_tok_stride;
            hot_k[dst_idx] = zf;
            hot_v[dst_idx] = zf;
        }
    }

    if (d == 0 && off_start == 0) {
        int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
        int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
        rebind_slot_one_head(g2c, c2g, W, M, dst_slot, blk);
        last_selected_step[static_cast<int64_t>(h) * W + dst_slot] = step;
    }
}

// Parallel prefill kernel: quantizes `n_full` full blocks -> pinned host INT8 KV (or GPU tile staging)
// AND computes + seals strict outward-rounded INT8 Quest index in ONE launch.
// Grid: (n_full, H_kv), Block: 256 (8 warps)
template <typename IN_T>
__global__ void prefill_full_blocks_host_and_index_kernel(
    const IN_T* __restrict__ k_in,
    const IN_T* __restrict__ v_in,
    int8_t* __restrict__ cpu_k_dev,        // [H_kv, cpu_M, B, D]
    int8_t* __restrict__ cpu_v_dev,        // [H_kv, cpu_M, B, D]
    float* __restrict__ cpu_k_scale_dev,   // [H_kv, cpu_M, B]
    float* __restrict__ cpu_v_scale_dev,   // [H_kv, cpu_M, B]
    int8_t* __restrict__ idx_k_min,        // [H_kv, M, D]
    int8_t* __restrict__ idx_k_max,        // [H_kv, M, D]
    float* __restrict__ idx_k_min_scale,   // [H_kv, M]
    float* __restrict__ idx_k_max_scale,   // [H_kv, M]
    int32_t H_kv,
    int32_t M,
    int32_t cpu_M,
    int32_t B,
    int32_t D,
    int64_t in_head_stride,
    int64_t in_tok_stride,
    int32_t in_tok_start,
    int32_t b_first,
    int32_t cpu_b_first,
    int32_t n_full,
    uint64_t retrieval_head_mask
) {
    int32_t rel_b = static_cast<int32_t>(blockIdx.x);
    int32_t h = static_cast<int32_t>(blockIdx.y);
    if (rel_b >= n_full || h >= H_kv) return;

    int32_t blk = b_first + rel_b;
    int32_t cpu_blk = cpu_b_first + rel_b;
    if (blk < 0 || blk >= M || cpu_blk < 0 || cpu_blk >= cpu_M) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int64_t block_elems = static_cast<int64_t>(B) * D;
    int64_t dst_blk_idx = static_cast<int64_t>(h) * M + blk;
    int64_t cpu_blk_idx = static_cast<int64_t>(h) * cpu_M + cpu_blk;

    int8_t* dst_k = cpu_k_dev + cpu_blk_idx * block_elems;
    int8_t* dst_v = cpu_v_dev + cpu_blk_idx * block_elems;
    float* sk_ptr = cpu_k_scale_dev + cpu_blk_idx * B;
    float* sv_ptr = cpu_v_scale_dev + cpu_blk_idx * B;

    int64_t in_head_base = static_cast<int64_t>(h) * in_head_stride;
    int32_t blk_tok_base = in_tok_start + rel_b * B;

    // 1) Quantize all B tokens to pinned host INT8 (8 warps in parallel)
    for (int32_t t = warp_id; t < B; t += 8) {
        const IN_T* tk = k_in + in_head_base + static_cast<int64_t>(blk_tok_base + t) * in_tok_stride;
        const IN_T* tv = v_in + in_head_base + static_cast<int64_t>(blk_tok_base + t) * in_tok_stride;
        quantize_token_to_int8_warp<IN_T>(
            tk, tv,
            dst_k + static_cast<int64_t>(t) * D,
            dst_v + static_cast<int64_t>(t) * D,
            sk_ptr + t,
            sv_ptr + t,
            D, lane
        );
    }

    // 2) Compute exact FP32 block k_min / k_max into shared memory (D <= 2048)
    //    (Sealed for all heads; local-only heads still skip scoring/Top-K/gather during decode.)
    (void)retrieval_head_mask;
    __shared__ float smem_kmin[2048];
    __shared__ float smem_kmax[2048];
    for (int32_t d = tid; d < D; d += 256) {
        float mn = INFINITY;
        float mx = -INFINITY;
        for (int32_t t = 0; t < B; ++t) {
            float fk = to_f32(k_in[in_head_base + static_cast<int64_t>(blk_tok_base + t) * in_tok_stride + d]);
            if (fk < mn) mn = fk;
            if (fk > mx) mx = fk;
        }
        smem_kmin[d] = mn;
        smem_kmax[d] = mx;
    }
    __syncthreads();

    // 3) Seal strict outward-rounded INT8 Quest index (warps 0 and 1)
    seal_int8_index_one_head(
        smem_kmin,
        smem_kmax,
        idx_k_min + dst_blk_idx * D,
        idx_k_max + dst_blk_idx * D,
        idx_k_min_scale + dst_blk_idx,
        idx_k_max_scale + dst_blk_idx,
        D, warp_id, lane
    );
}

// Parallel prefill kernel for Quest INT8 index + WHT-INT4 host KV compression.
// Grid: (n_full, H_kv), Block: 256 (8 warps)
template <typename IN_T, int D_CONST>
__global__ void prefill_full_blocks_wht_int4_and_quest_kernel(
    const IN_T* __restrict__ k_in,
    const IN_T* __restrict__ v_in,
    int8_t* __restrict__ cpu_k_dev,        // [H_kv, cpu_M, B, D_CONST/2]
    int8_t* __restrict__ cpu_v_dev,        // [H_kv, cpu_M, B, D_CONST/2]
    float* __restrict__ cpu_k_scale_dev,   // [H_kv, cpu_M, B]
    float* __restrict__ cpu_v_scale_dev,   // [H_kv, cpu_M, B]
    const float* __restrict__ wht_signs,   // [D_CONST]
    int8_t* __restrict__ idx_k_min,        // [H_kv, M, D_CONST]
    int8_t* __restrict__ idx_k_max,        // [H_kv, M, D_CONST]
    float* __restrict__ idx_k_min_scale,   // [H_kv, M]
    float* __restrict__ idx_k_max_scale,   // [H_kv, M]
    int32_t H_kv,
    int32_t M,
    int32_t cpu_M,
    int32_t B,
    int64_t in_head_stride,
    int64_t in_tok_stride,
    int32_t in_tok_start,
    int32_t b_first,
    int32_t cpu_b_first,
    int32_t n_full,
    uint64_t retrieval_head_mask
) {
    int32_t rel_b = static_cast<int32_t>(blockIdx.x);
    int32_t h = static_cast<int32_t>(blockIdx.y);
    if (rel_b >= n_full || h >= H_kv) return;

    int32_t blk = b_first + rel_b;
    int32_t cpu_blk = cpu_b_first + rel_b;
    if (blk < 0 || blk >= M || cpu_blk < 0 || cpu_blk >= cpu_M) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    constexpr int32_t D_HALF = D_CONST / 2;
    int64_t block_bytes = static_cast<int64_t>(B) * D_HALF;
    int64_t dst_blk_idx = static_cast<int64_t>(h) * M + blk;
    int64_t cpu_blk_idx = static_cast<int64_t>(h) * cpu_M + cpu_blk;

    uint8_t* dst_k = reinterpret_cast<uint8_t*>(cpu_k_dev) + cpu_blk_idx * block_bytes;
    uint8_t* dst_v = reinterpret_cast<uint8_t*>(cpu_v_dev) + cpu_blk_idx * block_bytes;
    float* sk_ptr = cpu_k_scale_dev + cpu_blk_idx * B;
    float* sv_ptr = cpu_v_scale_dev + cpu_blk_idx * B;

    int64_t in_head_base = static_cast<int64_t>(h) * in_head_stride;
    int32_t blk_tok_base = in_tok_start + rel_b * B;

    // 1) Quantize all B tokens to pinned host WHT-INT4 (8 warps in parallel)
    for (int32_t t = warp_id; t < B; t += 8) {
        const IN_T* tk = k_in + in_head_base + static_cast<int64_t>(blk_tok_base + t) * in_tok_stride;
        const IN_T* tv = v_in + in_head_base + static_cast<int64_t>(blk_tok_base + t) * in_tok_stride;
        quantize_token_to_wht_int4_warp<IN_T, D_CONST>(
            tk, tv, wht_signs,
            dst_k + static_cast<int64_t>(t) * D_HALF,
            dst_v + static_cast<int64_t>(t) * D_HALF,
            sk_ptr + t,
            sv_ptr + t,
            lane
        );
    }

    // 2) Compute exact FP32 block k_min / k_max into shared memory
    (void)retrieval_head_mask;
    __shared__ float smem_kmin[D_CONST];
    __shared__ float smem_kmax[D_CONST];
    for (int32_t d = tid; d < D_CONST; d += 256) {
        float mn = INFINITY;
        float mx = -INFINITY;
        for (int32_t t = 0; t < B; ++t) {
            float fk = to_f32(k_in[in_head_base + static_cast<int64_t>(blk_tok_base + t) * in_tok_stride + d]);
            if (fk < mn) mn = fk;
            if (fk > mx) mx = fk;
        }
        smem_kmin[d] = mn;
        smem_kmax[d] = mx;
    }
    __syncthreads();

    // 3) Seal strict outward-rounded INT8 Quest index (warps 0 and 1)
    seal_int8_index_one_head(
        smem_kmin,
        smem_kmax,
        idx_k_min + dst_blk_idx * D_CONST,
        idx_k_max + dst_blk_idx * D_CONST,
        idx_k_min_scale + dst_blk_idx,
        idx_k_max_scale + dst_blk_idx,
        D_CONST, warp_id, lane
    );
}

// Parallel prefill kernel for SphereIndex INT4 WHT: quantizes `n_full` full blocks ->
// pinned host KV (INT8 or WHT-INT4) AND seals SphereIndex INT4 + FP32 scale +
// FP16 (r_rope, r_nope) radii in ONE launch with zero shared memory.
// Grid: (n_full, H_kv), Block: 256 (8 warps)
template <typename IN_T, int D_CONST, bool HOST_WHT_INT4 = false>
__global__ void prefill_full_blocks_host_and_sphere_kernel(
    const IN_T* __restrict__ k_in,
    const IN_T* __restrict__ v_in,
    int8_t* __restrict__ cpu_k_dev,        // [H_kv, cpu_M, B, host_kv_dim]
    int8_t* __restrict__ cpu_v_dev,        // [H_kv, cpu_M, B, host_kv_dim]
    float* __restrict__ cpu_k_scale_dev,   // [H_kv, cpu_M, B]
    float* __restrict__ cpu_v_scale_dev,   // [H_kv, cpu_M, B]
    const float* __restrict__ wht_signs,   // [D_CONST]
    uint8_t* __restrict__ sphere_packed,   // [H_kv, M, D_CONST/2]
    float* __restrict__ sphere_scale,      // [H_kv, M]
    __half* __restrict__ sphere_radii,     // [H_kv, M, 2]
    int32_t H_kv,
    int32_t M,
    int32_t cpu_M,
    int32_t B,
    int32_t rope_dim,
    int64_t in_head_stride,
    int64_t in_tok_stride,
    int32_t in_tok_start,
    int32_t b_first,
    int32_t cpu_b_first,
    int32_t n_full,
    uint64_t retrieval_head_mask
) {
    int32_t rel_b = static_cast<int32_t>(blockIdx.x);
    int32_t h = static_cast<int32_t>(blockIdx.y);
    if (rel_b >= n_full || h >= H_kv) return;

    int32_t blk = b_first + rel_b;
    int32_t cpu_blk = cpu_b_first + rel_b;
    if (blk < 0 || blk >= M || cpu_blk < 0 || cpu_blk >= cpu_M) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int64_t dst_blk_idx = static_cast<int64_t>(h) * M + blk;
    int64_t cpu_blk_idx = static_cast<int64_t>(h) * cpu_M + cpu_blk;

    float* sk_ptr = cpu_k_scale_dev + cpu_blk_idx * B;
    float* sv_ptr = cpu_v_scale_dev + cpu_blk_idx * B;

    int64_t in_head_base = static_cast<int64_t>(h) * in_head_stride;
    int32_t blk_tok_base = in_tok_start + rel_b * B;

    // 1) Quantize all B tokens to pinned host KV (INT8 or WHT-INT4, 8 warps in parallel)
    if constexpr (HOST_WHT_INT4) {
        constexpr int32_t D_HALF = D_CONST / 2;
        int64_t block_bytes = static_cast<int64_t>(B) * D_HALF;
        uint8_t* dst_k = reinterpret_cast<uint8_t*>(cpu_k_dev) + cpu_blk_idx * block_bytes;
        uint8_t* dst_v = reinterpret_cast<uint8_t*>(cpu_v_dev) + cpu_blk_idx * block_bytes;
        for (int32_t t = warp_id; t < B; t += 8) {
            const IN_T* tk = k_in + in_head_base + static_cast<int64_t>(blk_tok_base + t) * in_tok_stride;
            const IN_T* tv = v_in + in_head_base + static_cast<int64_t>(blk_tok_base + t) * in_tok_stride;
            quantize_token_to_wht_int4_warp<IN_T, D_CONST>(
                tk, tv, wht_signs,
                dst_k + static_cast<int64_t>(t) * D_HALF,
                dst_v + static_cast<int64_t>(t) * D_HALF,
                sk_ptr + t,
                sv_ptr + t,
                lane
            );
        }
    } else {
        int64_t block_elems = static_cast<int64_t>(B) * D_CONST;
        int8_t* dst_k = cpu_k_dev + cpu_blk_idx * block_elems;
        int8_t* dst_v = cpu_v_dev + cpu_blk_idx * block_elems;
        for (int32_t t = warp_id; t < B; t += 8) {
            const IN_T* tk = k_in + in_head_base + static_cast<int64_t>(blk_tok_base + t) * in_tok_stride;
            const IN_T* tv = v_in + in_head_base + static_cast<int64_t>(blk_tok_base + t) * in_tok_stride;
            quantize_token_to_int8_warp<IN_T>(
                tk, tv,
                dst_k + static_cast<int64_t>(t) * D_CONST,
                dst_v + static_cast<int64_t>(t) * D_CONST,
                sk_ptr + t,
                sv_ptr + t,
                D_CONST, lane
            );
        }
    }

    // 2) Seal SphereIndex INT4 WHT + FP16 (r_rope, r_nope) radii directly from k_in (warp 0)
    //    Sealed for all heads so OKVS1 checkpoints remain deterministic and portable across masks.
    (void)retrieval_head_mask;
    if (warp_id == 0) {
        const IN_T* k_blk = k_in + in_head_base + static_cast<int64_t>(blk_tok_base) * in_tok_stride;
        sphere_seal_one_block_strided_warp<IN_T, D_CONST>(
            k_blk,
            in_tok_stride,
            wht_signs,
            B,
            rope_dim,
            sphere_packed + dst_blk_idx * (D_CONST / 2),
            sphere_scale + dst_blk_idx,
            sphere_radii + dst_blk_idx * 2,
            lane
        );
    }
}

template <typename HOT_T, typename IN_T>
__device__ __forceinline__ void copy_and_bind_prefill_block(
    const IN_T* __restrict__ k_in,
    const IN_T* __restrict__ v_in,
    HOT_T* __restrict__ hot_k,
    HOT_T* __restrict__ hot_v,
    int32_t* __restrict__ g2c,
    int32_t* __restrict__ c2g,
    int64_t* __restrict__ lrs,
    int32_t W,
    int32_t M,
    int32_t B,
    int32_t D,
    int64_t in_head_base,
    int64_t in_tok_stride,
    int64_t hot_head_base,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int32_t in_tok_start,
    int32_t b_first,
    int32_t blk,
    int32_t dst_slot,
    int64_t step,
    int tid
) {
    int32_t rel_b = blk - b_first;
    int32_t tok_base = in_tok_start + rel_b * B;
    int64_t block_elems = static_cast<int64_t>(B) * D;
    int64_t dst_base = hot_head_base + static_cast<int64_t>(dst_slot) * hot_slot_stride;
    for (int64_t idx = tid; idx < block_elems; idx += 256) {
        int64_t t = idx / D;
        int64_t d = idx - t * D;
        int64_t src_off = in_head_base + static_cast<int64_t>(tok_base + t) * in_tok_stride + d;
        int64_t dst_off = dst_base + t * hot_tok_stride + d;
        hot_k[dst_off] = convert_elem<HOT_T, IN_T>(k_in[src_off]);
        hot_v[dst_off] = convert_elem<HOT_T, IN_T>(v_in[src_off]);
    }
    if (tid == 0) {
        rebind_slot_one_head(g2c, c2g, W, M, dst_slot, blk);
        lrs[dst_slot] = step;
    }
    __syncthreads();
}

// Copies full blocks from a prefill chunk into their designated hot-slab slots
// (sink, initial sparse fill, local ring, and optional tail if trail == 0) and
// atomically updates `gpu_to_cpu`, `cpu_to_gpu`, `last_selected_step`, and
// `tail_k_min/max` (when `trail == 0`).
// Grid: (H_kv), Block: 256
template <typename HOT_T, typename IN_T>
__global__ void prefill_populate_hot_slab_kernel(
    const IN_T* __restrict__ k_in,
    const IN_T* __restrict__ v_in,
    HOT_T* __restrict__ hot_k,
    HOT_T* __restrict__ hot_v,
    float* __restrict__ tail_k_min,
    float* __restrict__ tail_k_max,
    int32_t* __restrict__ gpu_to_cpu,
    int32_t* __restrict__ cpu_to_gpu,
    int64_t* __restrict__ last_selected_step,
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int32_t B,
    int32_t D,
    int32_t sink_blocks,
    int32_t sparse_blocks,
    int32_t local_blocks,
    int64_t in_head_stride,
    int64_t in_tok_stride,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int32_t in_tok_start,
    int32_t b_first,
    int32_t n_full,
    int32_t final_n_blks,
    int32_t trail,
    int64_t step,
    uint64_t retrieval_head_mask,
    int32_t local_only_blocks
) {
    int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    int tid = threadIdx.x;
    const bool is_ret = is_retrieval_head(retrieval_head_mask, h);
    const int32_t head_local = is_ret ? local_blocks : local_only_blocks;
    const int32_t lstart = is_ret ? (sink_blocks + sparse_blocks) : (W - head_local);
    int32_t tail_slot = W - 1;
    int32_t last_blk = final_n_blks - 1;
    int32_t ring_start_blk = final_n_blks - head_local;
    if (ring_start_blk < sink_blocks) ring_start_blk = sink_blocks;

    int32_t b_end = b_first + n_full;
    int64_t in_head_base = static_cast<int64_t>(h) * in_head_stride;
    int64_t hot_head_base = static_cast<int64_t>(h) * hot_head_stride;

    int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
    int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
    int64_t* lrs = last_selected_step + static_cast<int64_t>(h) * W;

    // 1) Sink blocks in [b_first, min(b_end, sink_blocks))
    int32_t sink_end = (b_end < sink_blocks) ? b_end : sink_blocks;
    for (int32_t b = b_first; b < sink_end; ++b) {
        copy_and_bind_prefill_block<HOT_T, IN_T>(
            k_in, v_in, hot_k, hot_v, g2c, c2g, lrs, W, M, B, D,
            in_head_base, in_tok_stride, hot_head_base, hot_slot_stride, hot_tok_stride,
            in_tok_start, b_first, b, b, step, tid
        );
    }

    // 2) Initial sparse slots: retrieval heads only (local-only heads leave sparse slots empty/-INF).
    //    Populate most recent up to `sparse_blocks` eligible blocks within
    //    [max(b_first, sink_blocks), min(b_end, ring_start_blk)).
    //    On continuation chunks / multi-turn prompts (b_first > 0), only fill empty sparse slots
    //    so Quest-primed sparse blocks from prior turns/chunks are not clobbered.
    if (is_ret && sparse_blocks > 0 && ring_start_blk > sink_blocks) {
        int32_t sp_end = (b_end < ring_start_blk) ? b_end : ring_start_blk;
        int32_t sp_start = ring_start_blk - sparse_blocks;
        if (sp_start < sink_blocks) sp_start = sink_blocks;
        if (sp_start < b_first) sp_start = b_first;
        for (int32_t b = sp_start; b < sp_end; ++b) {
            int32_t sp_slot = sink_blocks + ((b - sink_blocks) % sparse_blocks);
            if (b_first > 0 && g2c[sp_slot] >= 0) {
                continue;
            }
            copy_and_bind_prefill_block<HOT_T, IN_T>(
                k_in, v_in, hot_k, hot_v, g2c, c2g, lrs, W, M, B, D,
                in_head_base, in_tok_stride, hot_head_base, hot_slot_stride, hot_tok_stride,
                in_tok_start, b_first, b, sp_slot, step, tid
            );
        }
    }

    // 3) Local ring blocks in [max(b_first, ring_start_blk), min(b_end, last_blk))
    if (head_local > 1 && last_blk > ring_start_blk) {
        int32_t r_start = (b_first > ring_start_blk) ? b_first : ring_start_blk;
        int32_t r_end = (b_end < last_blk) ? b_end : last_blk;
        int32_t ring_cap = head_local - 1;
        for (int32_t b = r_start; b < r_end; ++b) {
            int32_t r_slot = lstart + ((b - sink_blocks) % ring_cap);
            copy_and_bind_prefill_block<HOT_T, IN_T>(
                k_in, v_in, hot_k, hot_v, g2c, c2g, lrs, W, M, B, D,
                in_head_base, in_tok_stride, hot_head_base, hot_slot_stride, hot_tok_stride,
                in_tok_start, b_first, b, r_slot, step, tid
            );
        }
    }

    // 4) If trail == 0, `last_blk = b_end - 1` stays as active open block.
    //    Populate exact FP32 `tail_k_min`/`tail_k_max` so subsequent `begin_new_block` seals cleanly.
    if (trail == 0 && last_blk >= b_first && last_blk < b_end) {
        if (last_blk >= sink_blocks) {
            copy_and_bind_prefill_block<HOT_T, IN_T>(
                k_in, v_in, hot_k, hot_v, g2c, c2g, lrs, W, M, B, D,
                in_head_base, in_tok_stride, hot_head_base, hot_slot_stride, hot_tok_stride,
                in_tok_start, b_first, last_blk, tail_slot, step, tid
            );
        }
        if (tail_k_min != nullptr) {
            int32_t rel_b = last_blk - b_first;
            int32_t tok_base = in_tok_start + rel_b * B;
            float* tmin = tail_k_min + static_cast<int64_t>(h) * D;
            float* tmax = tail_k_max + static_cast<int64_t>(h) * D;
            for (int32_t d = tid; d < D; d += 256) {
                float mn = INFINITY;
                float mx = -INFINITY;
                for (int32_t t = 0; t < B; ++t) {
                    HOT_T kv = convert_elem<HOT_T, IN_T>(
                        k_in[in_head_base + static_cast<int64_t>(tok_base + t) * in_tok_stride + d]
                    );
                    float fk = to_f32(kv);
                    if (fk < mn) mn = fk;
                    if (fk > mx) mx = fk;
                }
                tmin[d] = mn;
                tmax[d] = mx;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 6b. Exact Chunked-Prefill Materialization into Shared 1-Layer GPU Scratch
// ----------------------------------------------------------------------------
// Materializes ALL prior tokens `[0 .. start_pos)` from pinned host INT8 UVA
// (plus any unsealed open-tail tokens `[full_blks * B .. start_pos)` from
// `hot_k`/`hot_v`) AND converts/appends `k_cur`/`v_cur` `[start_pos .. start_pos + n_tokens)`
// (zeroing padding `[start_pos + n_tokens .. total_kv_len)`) into contiguous
// GGML_HND `[H_kv, total_kv_len, D]` (`HOT_T`) scratch buffers.
template <typename HOT_T, typename IN_T>
__global__ void materialize_full_prefix_and_append_cur_kernel(
    const int8_t* __restrict__ cpu_k_dev,       // [H_kv, M, B, D]
    const int8_t* __restrict__ cpu_v_dev,       // [H_kv, M, B, D]
    const float*  __restrict__ cpu_k_scale_dev, // [H_kv, M, B]
    const float*  __restrict__ cpu_v_scale_dev, // [H_kv, M, B]
    const HOT_T*  __restrict__ hot_k,
    const HOT_T*  __restrict__ hot_v,
    const IN_T*   __restrict__ k_cur,
    const IN_T*   __restrict__ v_cur,
    HOT_T*        __restrict__ dst_k,           // [H_kv, total_kv_len, D]
    HOT_T*        __restrict__ dst_v,           // [H_kv, total_kv_len, D]
    int32_t H_kv,
    int32_t M,
    int32_t B,
    int32_t D,
    int32_t start_pos,
    int32_t n_tokens,
    int32_t total_kv_len,
    int32_t full_prefix_tokens,
    int32_t open_slot,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int64_t in_head_stride,
    int64_t in_tok_stride
) {
    const int64_t total_elems = static_cast<int64_t>(H_kv) * total_kv_len * D;
    const int64_t stride_h_dst = static_cast<int64_t>(total_kv_len) * D;
    const int32_t end_pos = start_pos + n_tokens;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_elems;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int32_t d = static_cast<int32_t>(idx % D);
        const int64_t ht = idx / D;
        const int32_t t = static_cast<int32_t>(ht % total_kv_len);
        const int32_t h = static_cast<int32_t>(ht / total_kv_len);

        HOT_T kv;
        HOT_T vv;
        if (t < full_prefix_tokens) {
            const int32_t blk = t / B;
            const int32_t off = t - blk * B;
            const int64_t tok_idx = (static_cast<int64_t>(h) * M + blk) * B + off;
            const int64_t elem_idx = tok_idx * D + d;
            const float ks = cpu_k_scale_dev[tok_idx];
            const float vs = cpu_v_scale_dev[tok_idx];
            kv = from_f32<HOT_T>(static_cast<float>(cpu_k_dev[elem_idx]) * ks);
            vv = from_f32<HOT_T>(static_cast<float>(cpu_v_dev[elem_idx]) * vs);
        } else if (t < start_pos) {
            const int32_t off = t - full_prefix_tokens;
            const int64_t src_off = static_cast<int64_t>(h) * hot_head_stride +
                                    static_cast<int64_t>(open_slot) * hot_slot_stride +
                                    static_cast<int64_t>(off) * hot_tok_stride + d;
            kv = hot_k[src_off];
            vv = hot_v[src_off];
        } else if (t < end_pos) {
            const int32_t tok = t - start_pos;
            const int64_t in_off = static_cast<int64_t>(h) * in_head_stride +
                                   static_cast<int64_t>(tok) * in_tok_stride + d;
            kv = convert_elem<HOT_T, IN_T>(k_cur[in_off]);
            vv = convert_elem<HOT_T, IN_T>(v_cur[in_off]);
        } else {
            kv = from_f32<HOT_T>(0.0f);
            vv = from_f32<HOT_T>(0.0f);
        }

        const int64_t dst_off = static_cast<int64_t>(h) * stride_h_dst +
                                static_cast<int64_t>(t) * D + d;
        dst_k[dst_off] = kv;
        dst_v[dst_off] = vv;
    }
}

// Non-UVA fallback: dequantize one GPU-staged prefix tile `[tile_b_start .. tile_b_start + tile_n_blks)`
// into `[H_kv, total_kv_len, D]` scratch K/V.
template <typename HOT_T>
__global__ void dequant_prefix_tile_to_scratch_kernel(
    const int8_t* __restrict__ tile_k_i8,    // [H_kv, tile_n_blks, B, D]
    const int8_t* __restrict__ tile_v_i8,    // [H_kv, tile_n_blks, B, D]
    const float*  __restrict__ tile_k_scale, // [H_kv, tile_n_blks, B]
    const float*  __restrict__ tile_v_scale, // [H_kv, tile_n_blks, B]
    HOT_T*        __restrict__ dst_k,        // [H_kv, total_kv_len, D]
    HOT_T*        __restrict__ dst_v,        // [H_kv, total_kv_len, D]
    int32_t H_kv,
    int32_t tile_n_blks,
    int32_t tile_tok_start,
    int32_t B,
    int32_t D,
    int32_t total_kv_len
) {
    const int32_t tile_tokens = tile_n_blks * B;
    const int64_t total_elems = static_cast<int64_t>(H_kv) * tile_tokens * D;
    const int64_t stride_h_dst = static_cast<int64_t>(total_kv_len) * D;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_elems;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int32_t d = static_cast<int32_t>(idx % D);
        const int64_t ht = idx / D;
        const int32_t lt = static_cast<int32_t>(ht % tile_tokens);
        const int32_t h = static_cast<int32_t>(ht / tile_tokens);

        const int64_t tok_idx = static_cast<int64_t>(h) * tile_tokens + lt;
        const int64_t elem_idx = tok_idx * D + d;
        const float ks = tile_k_scale[tok_idx];
        const float vs = tile_v_scale[tok_idx];

        const int64_t dst_off = static_cast<int64_t>(h) * stride_h_dst +
                                static_cast<int64_t>(tile_tok_start + lt) * D + d;
        dst_k[dst_off] = from_f32<HOT_T>(static_cast<float>(tile_k_i8[elem_idx]) * ks);
        dst_v[dst_off] = from_f32<HOT_T>(static_cast<float>(tile_v_i8[elem_idx]) * vs);
    }
}

// UVA WHT-INT4 prefix dequantizer: dequantizes `[0 .. full_prefix_tokens)` from pinned host
// WHT-INT4 UVA into `[H_kv, total_kv_len, D_CONST]` scratch K/V (1 warp per token, zero SMEM).
// Paired with `materialize_tail_and_cur_kernel` for `[full_prefix_tokens .. total_kv_len)`.
template <typename HOT_T, int D_CONST>
__global__ void dequant_prefix_uva_wht_int4_to_scratch_kernel(
    const int8_t* __restrict__ cpu_k_dev,       // [H_kv, M, B, D_CONST/2]
    const int8_t* __restrict__ cpu_v_dev,       // [H_kv, M, B, D_CONST/2]
    const float*  __restrict__ cpu_k_scale_dev, // [H_kv, M, B]
    const float*  __restrict__ cpu_v_scale_dev, // [H_kv, M, B]
    const float*  __restrict__ wht_signs,       // [D_CONST]
    HOT_T*        __restrict__ dst_k,           // [H_kv, total_kv_len, D_CONST]
    HOT_T*        __restrict__ dst_v,           // [H_kv, total_kv_len, D_CONST]
    int32_t H_kv,
    int32_t M,
    int32_t B,
    int32_t full_prefix_tokens,
    int32_t total_kv_len
) {
    if (full_prefix_tokens <= 0) return;
    constexpr int32_t D_HALF = D_CONST / 2;
    const int64_t total_toks = static_cast<int64_t>(H_kv) * full_prefix_tokens;
    const int64_t stride_h_dst = static_cast<int64_t>(total_kv_len) * D_CONST;
    const int warp_in_cta = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t warps_per_cta = static_cast<int64_t>(blockDim.x >> 5);
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * warps_per_cta;
    const uint8_t* cpu_k_u8 = reinterpret_cast<const uint8_t*>(cpu_k_dev);
    const uint8_t* cpu_v_u8 = reinterpret_cast<const uint8_t*>(cpu_v_dev);

    for (int64_t tok_global = static_cast<int64_t>(blockIdx.x) * warps_per_cta + warp_in_cta;
         tok_global < total_toks;
         tok_global += total_warps) {
        const int32_t h = static_cast<int32_t>(tok_global / full_prefix_tokens);
        const int32_t t = static_cast<int32_t>(tok_global - static_cast<int64_t>(h) * full_prefix_tokens);
        const int32_t blk = t / B;
        const int32_t off = t - blk * B;
        const int64_t src_tok_idx = (static_cast<int64_t>(h) * M + blk) * B + off;
        const int64_t dst_base = static_cast<int64_t>(h) * stride_h_dst + static_cast<int64_t>(t) * D_CONST;

        dequantize_token_from_wht_int4_warp<HOT_T, D_CONST>(
            cpu_k_u8 + src_tok_idx * D_HALF,
            cpu_v_u8 + src_tok_idx * D_HALF,
            cpu_k_scale_dev[src_tok_idx],
            cpu_v_scale_dev[src_tok_idx],
            wht_signs,
            dst_k + dst_base,
            dst_v + dst_base,
            lane
        );
    }
}

// Non-UVA fallback: dequantize one GPU-staged WHT-INT4 prefix tile -> `[H_kv, total_kv_len, D_CONST]`
template <typename HOT_T, int D_CONST>
__global__ void dequant_prefix_tile_wht_int4_to_scratch_kernel(
    const int8_t* __restrict__ tile_k_i8,    // [H_kv, tile_n_blks, B, D_CONST/2]
    const int8_t* __restrict__ tile_v_i8,    // [H_kv, tile_n_blks, B, D_CONST/2]
    const float*  __restrict__ tile_k_scale, // [H_kv, tile_n_blks, B]
    const float*  __restrict__ tile_v_scale, // [H_kv, tile_n_blks, B]
    const float*  __restrict__ wht_signs,    // [D_CONST]
    HOT_T*        __restrict__ dst_k,        // [H_kv, total_kv_len, D_CONST]
    HOT_T*        __restrict__ dst_v,        // [H_kv, total_kv_len, D_CONST]
    int32_t H_kv,
    int32_t tile_n_blks,
    int32_t tile_tok_start,
    int32_t B,
    int32_t total_kv_len
) {
    const int32_t tile_tokens = tile_n_blks * B;
    if (tile_tokens <= 0) return;
    constexpr int32_t D_HALF = D_CONST / 2;
    const int64_t total_toks = static_cast<int64_t>(H_kv) * tile_tokens;
    const int64_t stride_h_dst = static_cast<int64_t>(total_kv_len) * D_CONST;
    const int warp_in_cta = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t warps_per_cta = static_cast<int64_t>(blockDim.x >> 5);
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * warps_per_cta;
    const uint8_t* tile_k_u8 = reinterpret_cast<const uint8_t*>(tile_k_i8);
    const uint8_t* tile_v_u8 = reinterpret_cast<const uint8_t*>(tile_v_i8);

    for (int64_t tok_global = static_cast<int64_t>(blockIdx.x) * warps_per_cta + warp_in_cta;
         tok_global < total_toks;
         tok_global += total_warps) {
        const int32_t h = static_cast<int32_t>(tok_global / tile_tokens);
        const int32_t lt = static_cast<int32_t>(tok_global - static_cast<int64_t>(h) * tile_tokens);
        const int64_t dst_base = static_cast<int64_t>(h) * stride_h_dst +
                                 static_cast<int64_t>(tile_tok_start + lt) * D_CONST;

        dequantize_token_from_wht_int4_warp<HOT_T, D_CONST>(
            tile_k_u8 + tok_global * D_HALF,
            tile_v_u8 + tok_global * D_HALF,
            tile_k_scale[tok_global],
            tile_v_scale[tok_global],
            wht_signs,
            dst_k + dst_base,
            dst_v + dst_base,
            lane
        );
    }
}

// Non-UVA fallback: materialize open-tail `[full_prefix_tokens .. start_pos)`,
// current chunk `[start_pos .. start_pos + n_tokens)`, and zero pad `[start_pos + n_tokens .. total_kv_len)`.
template <typename HOT_T, typename IN_T>
__global__ void materialize_tail_and_cur_kernel(
    const HOT_T* __restrict__ hot_k,
    const HOT_T* __restrict__ hot_v,
    const IN_T*  __restrict__ k_cur,
    const IN_T*  __restrict__ v_cur,
    HOT_T*       __restrict__ dst_k, // [H_kv, total_kv_len, D]
    HOT_T*       __restrict__ dst_v, // [H_kv, total_kv_len, D]
    int32_t H_kv,
    int32_t D,
    int32_t full_prefix_tokens,
    int32_t start_pos,
    int32_t n_tokens,
    int32_t total_kv_len,
    int32_t open_slot,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int64_t in_head_stride,
    int64_t in_tok_stride
) {
    const int32_t rem_tokens = total_kv_len - full_prefix_tokens;
    if (rem_tokens <= 0) return;
    const int64_t total_elems = static_cast<int64_t>(H_kv) * rem_tokens * D;
    const int64_t stride_h_dst = static_cast<int64_t>(total_kv_len) * D;
    const int32_t end_pos = start_pos + n_tokens;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_elems;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int32_t d = static_cast<int32_t>(idx % D);
        const int64_t ht = idx / D;
        const int32_t rel_t = static_cast<int32_t>(ht % rem_tokens);
        const int32_t h = static_cast<int32_t>(ht / rem_tokens);
        const int32_t t = full_prefix_tokens + rel_t;

        HOT_T kv;
        HOT_T vv;
        if (t < start_pos) {
            const int32_t off = t - full_prefix_tokens;
            const int64_t src_off = static_cast<int64_t>(h) * hot_head_stride +
                                    static_cast<int64_t>(open_slot) * hot_slot_stride +
                                    static_cast<int64_t>(off) * hot_tok_stride + d;
            kv = hot_k[src_off];
            vv = hot_v[src_off];
        } else if (t < end_pos) {
            const int32_t tok = t - start_pos;
            const int64_t in_off = static_cast<int64_t>(h) * in_head_stride +
                                   static_cast<int64_t>(tok) * in_tok_stride + d;
            kv = convert_elem<HOT_T, IN_T>(k_cur[in_off]);
            vv = convert_elem<HOT_T, IN_T>(v_cur[in_off]);
        } else {
            kv = from_f32<HOT_T>(0.0f);
            vv = from_f32<HOT_T>(0.0f);
        }

        const int64_t dst_off = static_cast<int64_t>(h) * stride_h_dst +
                                static_cast<int64_t>(t) * D + d;
        dst_k[dst_off] = kv;
        dst_v[dst_off] = vv;
    }
}

// ----------------------------------------------------------------------------
// 7. GQA-Aware FP16 Attention Mask Builder for Unmodified `ggml_flash_attn_ext`
// ----------------------------------------------------------------------------
// Grid: (mask_heads), Block: 256
// `ggml_flash_attn_ext` indexes the mask head as `iq2 % mask->ne[2]` (NOT `iq2 / G`).
// - Shared mode (`mask_heads == 1`, default when `layer_retrieval_head_masks` is empty):
//   All KV heads share identical slot occupancy, so we read head 0 and emit
//   C row-major [1, mask_n_q_pad, W * B] <=> ggml ne = [W * B, mask_n_q_pad, 1, 1]
//   (unlocks `gqa_opt_applies == true` for D=512 MMA FlashAttention and indexed bias).
// - Per-head mode (`mask_heads == H_q`, when `layer_retrieval_head_masks` is active):
//   Expand KV head `h_kv = iq / G` across all `H_q` query heads:
//   C row-major [H_q, mask_n_q_pad, W * B] <=> ggml ne = [W * B, mask_n_q_pad, H_q, 1].
__global__ void build_hot_slab_mask_f16_kernel(
    const int32_t* __restrict__ gpu_to_cpu,  // [H_kv, W]
    __half* __restrict__ mask_f16,           // [mask_heads, mask_n_q_pad, W * B]
    int32_t mask_heads,
    int32_t H_q,
    int32_t H_kv,
    int32_t W,
    int32_t B,
    int32_t mask_n_q_pad,
    int32_t seq_len,
    const int32_t* __restrict__ d_seq_len_ptr
) {
    int32_t iq = static_cast<int32_t>(blockIdx.x);
    if (iq >= mask_heads) return;

    if (d_seq_len_ptr != nullptr) {
        seq_len = *d_seq_len_ptr;
    }

    int32_t h_kv = 0;
    if (mask_heads > 1) {
        int32_t G = H_q / H_kv;
        h_kv = iq / G;
    }
    int32_t kv_len = W * B;
    int32_t open_blk = (seq_len > 0) ? ((seq_len - 1) / B) : -1;
    int32_t open_valid = (seq_len > 0) ? (seq_len - open_blk * B) : 0;

    const int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h_kv) * W;
    __half* head_out = mask_f16 + static_cast<int64_t>(iq) * mask_n_q_pad * kv_len;

    __half h_zero = __float2half(0.0f);
    __half h_ninf = __float2half(-INFINITY);

    for (int32_t idx = threadIdx.x; idx < kv_len; idx += blockDim.x) {
        int32_t slot = idx / B;
        int32_t off = idx - slot * B;
        int32_t blk = g2c[slot];
        bool valid = (blk >= 0) && ((blk != open_blk) || (off < open_valid));
        __half val = valid ? h_zero : h_ninf;
        if (mask_n_q_pad == 1) {
            // Single-token decode fast path: 1 row per mask head (saves 64x mask VRAM & writes)
            head_out[idx] = val;
        } else {
            for (int32_t r = 0; r < mask_n_q_pad; ++r) {
                head_out[static_cast<int64_t>(r) * kv_len + idx] = val;
            }
        }
    }
}

// CUDA-graph-safe indexed relative-position table builder for Inkling 2 / relative-bias models.
// Grid: (1), Block: 256
// Writes `hot_rel_pos[W * B]` (int32_t, ggml ne = [W * B, 1]):
//   - Sparse slots `slot in [sink_blocks, lstart)` -> `n_relative_extent` (head-invariant overflow bin)
//   - Sink + local-ring + open-block slots -> head-0 `blk = gpu_to_cpu[slot]`; if unfilled or past
//     `open_valid` on `open_blk`, writes `n_relative_extent`; otherwise `dist = (seq_len - 1) - (blk*B + off)`
//     clamped to `n_relative_extent` whenever `dist < 0 || dist >= n_relative_extent`.
__global__ void build_hot_rel_pos_kernel(
    const int32_t* __restrict__ gpu_to_cpu,   // [H_kv, W] (head 0 read for head-invariant sink + local)
    int32_t* __restrict__ hot_rel_pos,        // [W * B]
    int32_t W,
    int32_t B,
    int32_t sink_blocks,
    int32_t lstart,
    int32_t n_relative_extent,
    int32_t seq_len,
    const int32_t* __restrict__ d_seq_len_ptr
) {
    if (d_seq_len_ptr != nullptr) {
        seq_len = *d_seq_len_ptr;
    }

    const int32_t kv_len = W * B;
    const int32_t q_pos = seq_len - 1;
    const int32_t open_blk = (seq_len > 0) ? ((seq_len - 1) / B) : -1;
    const int32_t open_valid = (seq_len > 0) ? (seq_len - open_blk * B) : 0;

    for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < kv_len; idx += static_cast<int32_t>(blockDim.x)) {
        if (seq_len <= 0) {
            hot_rel_pos[idx] = n_relative_extent;
            continue;
        }
        const int32_t slot = idx / B;
        const int32_t off = idx - slot * B;
        if (slot >= sink_blocks && slot < lstart) {
            hot_rel_pos[idx] = n_relative_extent;
            continue;
        }
        const int32_t blk = gpu_to_cpu[slot];
        if (blk < 0 || (blk == open_blk && off >= open_valid)) {
            hot_rel_pos[idx] = n_relative_extent;
            continue;
        }
        const int32_t tok_pos = blk * B + off;
        const int32_t dist = q_pos - tok_pos;
        hot_rel_pos[idx] = (dist >= 0 && dist < n_relative_extent) ? dist : n_relative_extent;
    }
}

// ----------------------------------------------------------------------------
// 7b. Truncation Helpers: Re-seed Hot Slab, Zero Tail & Recompute Extrema, Zero Stale Index
// ----------------------------------------------------------------------------

// Grid: (H_kv), Block: 256
__global__ void apply_reseeded_tables_kernel(
    const int32_t* __restrict__ gpu_to_cpu,   // [H_kv, W] (already populated)
    int32_t* __restrict__ cpu_to_gpu,         // [H_kv, M] (pre-filled with -1)
    int64_t* __restrict__ last_selected_step, // [H_kv, W] (pre-zeroed)
    int32_t H_kv,
    int32_t W,
    int32_t M,
    int64_t step
) {
    int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;
    const int32_t* g2c = gpu_to_cpu + static_cast<int64_t>(h) * W;
    int32_t* c2g = cpu_to_gpu + static_cast<int64_t>(h) * M;
    int64_t* lrs = last_selected_step + static_cast<int64_t>(h) * W;
    for (int32_t s = static_cast<int32_t>(threadIdx.x); s < W; s += static_cast<int32_t>(blockDim.x)) {
        int32_t blk = g2c[s];
        if (blk >= 0 && blk < M) {
            c2g[blk] = s;
            lrs[s] = step;
        }
    }
}

// Grid: (W, H_kv), Block: 256 — UVA fast path for re-seeding hot slab from pinned host INT8
template <typename F>
__global__ void reseed_hot_slab_uva_kernel(
    const int8_t* __restrict__ cpu_k,
    const int8_t* __restrict__ cpu_v,
    const float*  __restrict__ cpu_k_scale,
    const float*  __restrict__ cpu_v_scale,
    const int32_t* __restrict__ gpu_to_cpu,
    F* __restrict__ hot_k,
    F* __restrict__ hot_v,
    int32_t H_kv,
    int32_t M,
    int32_t max_valid_blk,
    int32_t W,
    int32_t B,
    int32_t D,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride
) {
    int32_t slot = static_cast<int32_t>(blockIdx.x);
    int32_t h = static_cast<int32_t>(blockIdx.y);
    if (slot >= W || h >= H_kv) return;

    int32_t src_b = gpu_to_cpu[static_cast<int64_t>(h) * W + slot];
    if (src_b < 0 || src_b >= M || src_b >= max_valid_blk) return;

    int64_t block_elems = static_cast<int64_t>(B) * D;
    int64_t src_blk_idx = static_cast<int64_t>(h) * M + src_b;
    const int8_t* src_k = cpu_k + src_blk_idx * block_elems;
    const int8_t* src_v = cpu_v + src_blk_idx * block_elems;
    const float* sk_ptr = cpu_k_scale + src_blk_idx * B;
    const float* sv_ptr = cpu_v_scale + src_blk_idx * B;

    int64_t dst_base = static_cast<int64_t>(h) * hot_head_stride +
                       static_cast<int64_t>(slot) * hot_slot_stride;
    F* dst_k_base = hot_k + dst_base;
    F* dst_v_base = hot_v + dst_base;

    if ((D & 3) == 0 &&
        (((reinterpret_cast<uintptr_t>(src_k) | reinterpret_cast<uintptr_t>(src_v)) & 3u) == 0u)) {
        int64_t vecs = block_elems >> 2;
        const uint32_t* sk4 = reinterpret_cast<const uint32_t*>(src_k);
        const uint32_t* sv4 = reinterpret_cast<const uint32_t*>(src_v);
        for (int64_t v = threadIdx.x; v < vecs; v += blockDim.x) {
            int64_t base = v << 2;
            int64_t tok = base / D;
            int64_t d0 = base - tok * D;
            float ks = sk_ptr[tok];
            float vs = sv_ptr[tok];

            uint32_t pk = sk4[v];
            uint32_t pv = sv4[v];
            int8_t ck[4];
            int8_t cv[4];
            memcpy(ck, &pk, sizeof(ck));
            memcpy(cv, &pv, sizeof(cv));

            int64_t dst_off = tok * hot_tok_stride + d0;
            dst_k_base[dst_off + 0] = from_f32<F>(static_cast<float>(ck[0]) * ks);
            dst_k_base[dst_off + 1] = from_f32<F>(static_cast<float>(ck[1]) * ks);
            dst_k_base[dst_off + 2] = from_f32<F>(static_cast<float>(ck[2]) * ks);
            dst_k_base[dst_off + 3] = from_f32<F>(static_cast<float>(ck[3]) * ks);

            dst_v_base[dst_off + 0] = from_f32<F>(static_cast<float>(cv[0]) * vs);
            dst_v_base[dst_off + 1] = from_f32<F>(static_cast<float>(cv[1]) * vs);
            dst_v_base[dst_off + 2] = from_f32<F>(static_cast<float>(cv[2]) * vs);
            dst_v_base[dst_off + 3] = from_f32<F>(static_cast<float>(cv[3]) * vs);
        }
    } else {
        for (int64_t idx = threadIdx.x; idx < block_elems; idx += blockDim.x) {
            int64_t tok = idx / D;
            int64_t d = idx - tok * D;
            float ks = sk_ptr[tok];
            float vs = sv_ptr[tok];
            int64_t dst_off = tok * hot_tok_stride + d;
            dst_k_base[dst_off] = from_f32<F>(static_cast<float>(src_k[idx]) * ks);
            dst_v_base[dst_off] = from_f32<F>(static_cast<float>(src_v[idx]) * vs);
        }
    }
}

// Grid: (W, H_kv), Block: 256 (8 warps) — UVA fast path for re-seeding hot slab from pinned host WHT-INT4
template <typename F, int D_CONST>
__global__ void reseed_hot_slab_uva_wht_int4_kernel(
    const int8_t* __restrict__ cpu_k,
    const int8_t* __restrict__ cpu_v,
    const float*  __restrict__ cpu_k_scale,
    const float*  __restrict__ cpu_v_scale,
    const float*  __restrict__ wht_signs,
    const int32_t* __restrict__ gpu_to_cpu,
    F* __restrict__ hot_k,
    F* __restrict__ hot_v,
    int32_t H_kv,
    int32_t M,
    int32_t max_valid_blk,
    int32_t W,
    int32_t B,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride
) {
    int32_t slot = static_cast<int32_t>(blockIdx.x);
    int32_t h = static_cast<int32_t>(blockIdx.y);
    if (slot >= W || h >= H_kv) return;

    int32_t src_b = gpu_to_cpu[static_cast<int64_t>(h) * W + slot];
    if (src_b < 0 || src_b >= M || src_b >= max_valid_blk) return;

    constexpr int32_t D_HALF = D_CONST / 2;
    int64_t block_bytes = static_cast<int64_t>(B) * D_HALF;
    int64_t src_blk_idx = static_cast<int64_t>(h) * M + src_b;
    const uint8_t* src_k = reinterpret_cast<const uint8_t*>(cpu_k) + src_blk_idx * block_bytes;
    const uint8_t* src_v = reinterpret_cast<const uint8_t*>(cpu_v) + src_blk_idx * block_bytes;
    const float* sk_ptr = cpu_k_scale + src_blk_idx * B;
    const float* sv_ptr = cpu_v_scale + src_blk_idx * B;

    int64_t dst_base = static_cast<int64_t>(h) * hot_head_stride +
                       static_cast<int64_t>(slot) * hot_slot_stride;
    F* dst_k_base = hot_k + dst_base;
    F* dst_v_base = hot_v + dst_base;

    int warp_id = static_cast<int>(threadIdx.x) >> 5;
    int lane = static_cast<int>(threadIdx.x) & 31;
    for (int32_t tok = warp_id; tok < B; tok += 8) {
        dequantize_token_from_wht_int4_warp<F, D_CONST>(
            src_k + static_cast<int64_t>(tok) * D_HALF,
            src_v + static_cast<int64_t>(tok) * D_HALF,
            sk_ptr[tok],
            sv_ptr[tok],
            wht_signs,
            dst_k_base + static_cast<int64_t>(tok) * hot_tok_stride,
            dst_v_base + static_cast<int64_t>(tok) * hot_tok_stride,
            lane
        );
    }
}

// Grid: (H_kv), Block: 256 — Zeroes open_slot tokens [open_valid .. B) and recomputes
// exact FP32 tail_k_min / tail_k_max strictly over [0 .. open_valid).
template <typename F>
__global__ void truncate_open_slot_and_recompute_tail_kernel(
    F* __restrict__ hot_k,
    F* __restrict__ hot_v,
    float* __restrict__ tail_k_min, // [H_kv, D]
    float* __restrict__ tail_k_max, // [H_kv, D]
    int32_t H_kv,
    int32_t B,
    int32_t D,
    int64_t hot_head_stride,
    int64_t hot_slot_stride,
    int64_t hot_tok_stride,
    int32_t open_slot,
    int32_t open_valid
) {
    int32_t h = static_cast<int32_t>(blockIdx.x);
    if (h >= H_kv) return;

    int64_t slot_base = static_cast<int64_t>(h) * hot_head_stride +
                        static_cast<int64_t>(open_slot) * hot_slot_stride;
    const bool track_tail = (tail_k_min != nullptr);
    float* tmin = track_tail ? (tail_k_min + static_cast<int64_t>(h) * D) : nullptr;
    float* tmax = track_tail ? (tail_k_max + static_cast<int64_t>(h) * D) : nullptr;
    F zf = from_f32<F>(0.0f);

    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < D; d += static_cast<int32_t>(blockDim.x)) {
        if (track_tail) {
            float mn = INFINITY;
            float mx = -INFINITY;
            for (int32_t t = 0; t < open_valid; ++t) {
                float fk = to_f32(hot_k[slot_base + static_cast<int64_t>(t) * hot_tok_stride + d]);
                if (fk < mn) mn = fk;
                if (fk > mx) mx = fk;
            }
            tmin[d] = (open_valid > 0) ? mn : 0.0f;
            tmax[d] = (open_valid > 0) ? mx : 0.0f;
        }

        for (int32_t t = open_valid; t < B; ++t) {
            int64_t off = slot_base + static_cast<int64_t>(t) * hot_tok_stride + d;
            hot_k[off] = zf;
            hot_v[off] = zf;
        }
    }
}

// Grid: (n_blks, H_kv), Block: 256 — Zeroes stale GPU SphereIndex entries for truncated blocks [b_start .. b_start+n_blks)
__global__ void zero_sphere_index_range_kernel(
    uint8_t* __restrict__ sphere_packed,
    float*   __restrict__ sphere_scale,
    __half*  __restrict__ sphere_radii,
    int32_t H_kv,
    int32_t M,
    int32_t D,
    int32_t b_start,
    int32_t n_blks
) {
    int32_t rel_b = static_cast<int32_t>(blockIdx.x);
    int32_t h = static_cast<int32_t>(blockIdx.y);
    if (rel_b >= n_blks || h >= H_kv) return;
    int32_t blk = b_start + rel_b;
    if (blk < 0 || blk >= M) return;

    int64_t blk_idx = static_cast<int64_t>(h) * M + blk;
    int32_t d_half = D >> 1;
    uint8_t* p = sphere_packed + blk_idx * d_half;
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < d_half; i += static_cast<int32_t>(blockDim.x)) {
        p[i] = 0u;
    }
    if (threadIdx.x == 0) {
        sphere_scale[blk_idx] = 0.0f;
        sphere_radii[blk_idx * 2 + 0] = __float2half(0.0f);
        sphere_radii[blk_idx * 2 + 1] = __float2half(0.0f);
    }
}

// Grid: (n_blks, H_kv), Block: 256 — Zeroes stale GPU Quest index entries for truncated blocks [b_start .. b_start+n_blks)
__global__ void zero_quest_index_range_kernel(
    int8_t* __restrict__ idx_k_min,
    int8_t* __restrict__ idx_k_max,
    float*  __restrict__ idx_k_min_scale,
    float*  __restrict__ idx_k_max_scale,
    int32_t H_kv,
    int32_t M,
    int32_t D,
    int32_t b_start,
    int32_t n_blks
) {
    int32_t rel_b = static_cast<int32_t>(blockIdx.x);
    int32_t h = static_cast<int32_t>(blockIdx.y);
    if (rel_b >= n_blks || h >= H_kv) return;
    int32_t blk = b_start + rel_b;
    if (blk < 0 || blk >= M) return;

    int64_t blk_idx = static_cast<int64_t>(h) * M + blk;
    int8_t* kmn = idx_k_min + blk_idx * D;
    int8_t* kmx = idx_k_max + blk_idx * D;
    for (int32_t d = static_cast<int32_t>(threadIdx.x); d < D; d += static_cast<int32_t>(blockDim.x)) {
        kmn[d] = 0;
        kmx[d] = 0;
    }
    if (threadIdx.x == 0) {
        idx_k_min_scale[blk_idx] = 0.0f;
        idx_k_max_scale[blk_idx] = 0.0f;
    }
}

// ----------------------------------------------------------------------------
// Helper to fill int32 buffer with -1 on GPU
// ----------------------------------------------------------------------------
__global__ void fill_i32_kernel(int32_t* __restrict__ dst, int64_t n, int32_t val) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

inline void launch_fill_i32(int32_t* dst, int64_t n, int32_t val, cudaStream_t stream) {
    if (n <= 0) return;
    unsigned int threads = 256;
    unsigned int blocks = static_cast<unsigned int>((n + threads - 1) / threads);
    fill_i32_kernel<<<blocks, threads, 0, stream>>>(dst, n, val);
}

// ----------------------------------------------------------------------------
// Explicit Template Dispatch Helpers (avoids <<<...>>> in generic lambdas)
// ----------------------------------------------------------------------------

template <typename F>
inline void dispatch_flush_rotate(
    const OasisGgmlConfig& cfg,
    OasisGgmlLayerState& st,
    const float* d_wht_signs,
    int8_t* cpu_k_dev,
    int8_t* cpu_v_dev,
    float* cpu_k_scale_dev,
    float* cpu_v_scale_dev,
    int32_t prev_slot,
    int32_t prev_blk,
    int32_t cpu_M,
    int32_t cpu_dst_blk,
    int32_t ring_slot,
    int32_t new_slot,
    int32_t new_blk,
    const int32_t* d_seq_len_ptr,
    const int64_t* d_step_ptr,
    uint64_t retrieval_head_mask,
    cudaStream_t stream
) {
    const unsigned int grid_x = static_cast<unsigned int>(cfg.n_head_kv);
    const bool is_wht4 = (cfg.host_quant == OasisHostQuantMode::WHT_INT4);
    const int32_t local_only_blocks = cfg.effective_local_only_blocks();
    if (cfg.index_mode == OasisIndexMode::SPHERE_INT4) {
        __half* radii_h = reinterpret_cast<__half*>(st.sphere_radii);
        #define LAUNCH_FLUSH_SPHERE(D_CONST, WHT4_FLAG)                                        \
            flush_rotate_zero_seal_sphere_kernel<F, D_CONST, WHT4_FLAG><<<grid_x, 256, 0, stream>>>( \
                reinterpret_cast<F*>(st.hot_k), reinterpret_cast<F*>(st.hot_v),                \
                cpu_k_dev, cpu_v_dev, cpu_k_scale_dev, cpu_v_scale_dev,                        \
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,                           \
                d_wht_signs, st.sphere_packed, st.sphere_scale, radii_h,                       \
                cfg.n_head_kv, cfg.resident_blocks(), cfg.max_blocks(), cfg.block_size,        \
                cfg.rope_dim, cfg.max_seq_len, cfg.sink_blocks, cfg.local_blocks,              \
                cfg.local_slot_start(),                                                        \
                cfg.hot_head_stride(), cfg.hot_slot_stride(), cfg.hot_tok_stride(),            \
                prev_slot, prev_blk, cpu_M, cpu_dst_blk, ring_slot, new_slot, new_blk,         \
                st.step, d_seq_len_ptr, d_step_ptr, retrieval_head_mask, local_only_blocks)
        if (is_wht4) {
            if (cfg.head_dim == 64)       { LAUNCH_FLUSH_SPHERE(64, true); }
            else if (cfg.head_dim == 128) { LAUNCH_FLUSH_SPHERE(128, true); }
            else if (cfg.head_dim == 192) { LAUNCH_FLUSH_SPHERE(192, true); }
            else if (cfg.head_dim == 256) { LAUNCH_FLUSH_SPHERE(256, true); }
            else if (cfg.head_dim == 320) { LAUNCH_FLUSH_SPHERE(320, true); }
            else if (cfg.head_dim == 512) { LAUNCH_FLUSH_SPHERE(512, true); }
        } else {
            if (cfg.head_dim == 64)       { LAUNCH_FLUSH_SPHERE(64, false); }
            else if (cfg.head_dim == 128) { LAUNCH_FLUSH_SPHERE(128, false); }
            else if (cfg.head_dim == 192) { LAUNCH_FLUSH_SPHERE(192, false); }
            else if (cfg.head_dim == 256) { LAUNCH_FLUSH_SPHERE(256, false); }
            else if (cfg.head_dim == 320) { LAUNCH_FLUSH_SPHERE(320, false); }
            else if (cfg.head_dim == 512) { LAUNCH_FLUSH_SPHERE(512, false); }
        }
        #undef LAUNCH_FLUSH_SPHERE
        return;
    }

    if (is_wht4) {
        #define LAUNCH_FLUSH_QUEST_WHT4(D_CONST)                                               \
            flush_rotate_zero_seal_quest_wht_int4_kernel<F, D_CONST><<<grid_x, 256, 0, stream>>>( \
                reinterpret_cast<F*>(st.hot_k), reinterpret_cast<F*>(st.hot_v),                \
                cpu_k_dev, cpu_v_dev, cpu_k_scale_dev, cpu_v_scale_dev, d_wht_signs,           \
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,                           \
                st.tail_k_min, st.tail_k_max, st.idx_k_min, st.idx_k_max,                      \
                st.idx_k_min_scale, st.idx_k_max_scale,                                        \
                cfg.n_head_kv, cfg.resident_blocks(), cfg.max_blocks(), cfg.block_size,        \
                cfg.max_seq_len, cfg.sink_blocks, cfg.local_blocks, cfg.local_slot_start(),    \
                cfg.hot_head_stride(), cfg.hot_slot_stride(), cfg.hot_tok_stride(),            \
                prev_slot, prev_blk, cpu_M, cpu_dst_blk, ring_slot, new_slot, new_blk,         \
                st.step, d_seq_len_ptr, d_step_ptr, retrieval_head_mask, local_only_blocks)
        if (cfg.head_dim == 64)       { LAUNCH_FLUSH_QUEST_WHT4(64); }
        else if (cfg.head_dim == 128) { LAUNCH_FLUSH_QUEST_WHT4(128); }
        else if (cfg.head_dim == 192) { LAUNCH_FLUSH_QUEST_WHT4(192); }
        else if (cfg.head_dim == 256) { LAUNCH_FLUSH_QUEST_WHT4(256); }
        else if (cfg.head_dim == 320) { LAUNCH_FLUSH_QUEST_WHT4(320); }
        else if (cfg.head_dim == 512) { LAUNCH_FLUSH_QUEST_WHT4(512); }
        #undef LAUNCH_FLUSH_QUEST_WHT4
        return;
    }

    flush_rotate_zero_seal_rebind_kernel<F><<<grid_x, 256, 0, stream>>>(
        reinterpret_cast<F*>(st.hot_k),
        reinterpret_cast<F*>(st.hot_v),
        cpu_k_dev,
        cpu_v_dev,
        cpu_k_scale_dev,
        cpu_v_scale_dev,
        st.gpu_to_cpu,
        st.cpu_to_gpu,
        st.last_selected_step,
        st.tail_k_min,
        st.tail_k_max,
        st.idx_k_min,
        st.idx_k_max,
        st.idx_k_min_scale,
        st.idx_k_max_scale,
        cfg.n_head_kv,
        cfg.resident_blocks(),
        cfg.max_blocks(),
        cfg.block_size,
        cfg.head_dim,
        cfg.max_seq_len,
        cfg.sink_blocks,
        cfg.local_blocks,
        cfg.local_slot_start(),
        cfg.hot_head_stride(),
        cfg.hot_slot_stride(),
        cfg.hot_tok_stride(),
        prev_slot,
        prev_blk,
        cpu_M,
        cpu_dst_blk,
        ring_slot,
        new_slot,
        new_blk,
        st.step,
        d_seq_len_ptr,
        d_step_ptr,
        retrieval_head_mask,
        local_only_blocks
    );
}

template <typename HOT_T, typename IN_T>
inline void dispatch_append_decode_dynamic(
    const OasisGgmlConfig& cfg,
    OasisGgmlLayerState& st,
    const void* k_new_dev,
    const void* v_new_dev,
    cudaStream_t stream
) {
    append_decode_token_dynamic_kernel<HOT_T, IN_T><<<1, 256, 0, stream>>>(
        reinterpret_cast<HOT_T*>(st.hot_k),
        reinterpret_cast<HOT_T*>(st.hot_v),
        st.tail_k_min,
        st.tail_k_max,
        st.gpu_to_cpu,
        st.cpu_to_gpu,
        st.last_selected_step,
        reinterpret_cast<const IN_T*>(k_new_dev),
        reinterpret_cast<const IN_T*>(v_new_dev),
        st.d_seq_len,
        st.d_step,
        cfg.n_head_kv,
        cfg.resident_blocks(),
        cfg.max_blocks(),
        cfg.block_size,
        cfg.head_dim,
        cfg.max_seq_len,
        cfg.sink_blocks,
        cfg.hot_head_stride(),
        cfg.hot_slot_stride(),
        cfg.hot_tok_stride()
    );
}

template <typename HOT_T, typename IN_T>
inline void dispatch_append_decode(
    const OasisGgmlConfig& cfg,
    OasisGgmlLayerState& st,
    const void* k_new_dev,
    const void* v_new_dev,
    int32_t blk,
    int32_t off,
    int32_t dst_slot,
    unsigned int blocks,
    unsigned int threads,
    cudaStream_t stream
) {
    append_decode_token_kernel<HOT_T, IN_T><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<HOT_T*>(st.hot_k),
        reinterpret_cast<HOT_T*>(st.hot_v),
        st.tail_k_min,
        st.tail_k_max,
        st.gpu_to_cpu,
        st.cpu_to_gpu,
        st.last_selected_step,
        reinterpret_cast<const IN_T*>(k_new_dev),
        reinterpret_cast<const IN_T*>(v_new_dev),
        cfg.n_head_kv,
        cfg.resident_blocks(),
        cfg.max_blocks(),
        cfg.head_dim,
        cfg.hot_head_stride(),
        cfg.hot_slot_stride(),
        cfg.hot_tok_stride(),
        blk,
        off,
        dst_slot,
        st.step
    );
}

template <typename HOT_T, typename IN_T>
inline void dispatch_append_partial(
    const OasisGgmlConfig& cfg,
    OasisGgmlLayerState& st,
    const void* k_dev,
    const void* v_dev,
    int64_t in_head_stride,
    int64_t in_tok_stride,
    int32_t in_tok_start,
    int32_t blk,
    int32_t off_start,
    int32_t count,
    int32_t dst_slot,
    bool zero_tail,
    unsigned int blocks,
    unsigned int threads,
    cudaStream_t stream
) {
    append_partial_block_kernel<HOT_T, IN_T><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<HOT_T*>(st.hot_k),
        reinterpret_cast<HOT_T*>(st.hot_v),
        st.tail_k_min,
        st.tail_k_max,
        st.gpu_to_cpu,
        st.cpu_to_gpu,
        st.last_selected_step,
        reinterpret_cast<const IN_T*>(k_dev),
        reinterpret_cast<const IN_T*>(v_dev),
        cfg.n_head_kv,
        cfg.resident_blocks(),
        cfg.max_blocks(),
        cfg.block_size,
        cfg.head_dim,
        in_head_stride,
        in_tok_stride,
        cfg.hot_head_stride(),
        cfg.hot_slot_stride(),
        cfg.hot_tok_stride(),
        in_tok_start,
        blk,
        off_start,
        count,
        dst_slot,
        zero_tail,
        st.step
    );
}

template <typename IN_T>
inline void dispatch_prefill_full(
    const OasisGgmlConfig& cfg,
    OasisGgmlLayerState& st,
    const float* d_wht_signs,
    int8_t* cpu_k_dev,
    int8_t* cpu_v_dev,
    float* cpu_k_scale_dev,
    float* cpu_v_scale_dev,
    int32_t cpu_M,
    const void* k_dev,
    const void* v_dev,
    int64_t in_head_stride,
    int64_t in_tok_stride,
    int32_t in_off,
    int32_t b_first,
    int32_t cpu_b_first,
    int32_t n_full,
    cudaStream_t stream
) {
    dim3 grid_full(static_cast<unsigned int>(n_full), static_cast<unsigned int>(cfg.n_head_kv));
    const bool is_wht4 = (cfg.host_quant == OasisHostQuantMode::WHT_INT4);
    if (cfg.index_mode == OasisIndexMode::SPHERE_INT4) {
        __half* radii_h = reinterpret_cast<__half*>(st.sphere_radii);
        #define LAUNCH_PREFILL_SPHERE(D_CONST, WHT4_FLAG)                                      \
            prefill_full_blocks_host_and_sphere_kernel<IN_T, D_CONST, WHT4_FLAG><<<grid_full, 256, 0, stream>>>( \
                reinterpret_cast<const IN_T*>(k_dev), reinterpret_cast<const IN_T*>(v_dev),    \
                cpu_k_dev, cpu_v_dev, cpu_k_scale_dev, cpu_v_scale_dev,                        \
                d_wht_signs, st.sphere_packed, st.sphere_scale, radii_h,                       \
                cfg.n_head_kv, cfg.max_blocks(), cpu_M, cfg.block_size, cfg.rope_dim,          \
                in_head_stride, in_tok_stride, in_off, b_first, cpu_b_first, n_full,           \
                st.retrieval_head_mask)
        if (is_wht4) {
            if (cfg.head_dim == 64)       { LAUNCH_PREFILL_SPHERE(64, true); }
            else if (cfg.head_dim == 128) { LAUNCH_PREFILL_SPHERE(128, true); }
            else if (cfg.head_dim == 192) { LAUNCH_PREFILL_SPHERE(192, true); }
            else if (cfg.head_dim == 256) { LAUNCH_PREFILL_SPHERE(256, true); }
            else if (cfg.head_dim == 320) { LAUNCH_PREFILL_SPHERE(320, true); }
            else if (cfg.head_dim == 512) { LAUNCH_PREFILL_SPHERE(512, true); }
        } else {
            if (cfg.head_dim == 64)       { LAUNCH_PREFILL_SPHERE(64, false); }
            else if (cfg.head_dim == 128) { LAUNCH_PREFILL_SPHERE(128, false); }
            else if (cfg.head_dim == 192) { LAUNCH_PREFILL_SPHERE(192, false); }
            else if (cfg.head_dim == 256) { LAUNCH_PREFILL_SPHERE(256, false); }
            else if (cfg.head_dim == 320) { LAUNCH_PREFILL_SPHERE(320, false); }
            else if (cfg.head_dim == 512) { LAUNCH_PREFILL_SPHERE(512, false); }
        }
        #undef LAUNCH_PREFILL_SPHERE
        return;
    }

    if (is_wht4) {
        #define LAUNCH_PREFILL_QUEST_WHT4(D_CONST)                                             \
            prefill_full_blocks_wht_int4_and_quest_kernel<IN_T, D_CONST><<<grid_full, 256, 0, stream>>>( \
                reinterpret_cast<const IN_T*>(k_dev), reinterpret_cast<const IN_T*>(v_dev),    \
                cpu_k_dev, cpu_v_dev, cpu_k_scale_dev, cpu_v_scale_dev, d_wht_signs,           \
                st.idx_k_min, st.idx_k_max, st.idx_k_min_scale, st.idx_k_max_scale,            \
                cfg.n_head_kv, cfg.max_blocks(), cpu_M, cfg.block_size,                        \
                in_head_stride, in_tok_stride, in_off, b_first, cpu_b_first, n_full,           \
                st.retrieval_head_mask)
        if (cfg.head_dim == 64)       { LAUNCH_PREFILL_QUEST_WHT4(64); }
        else if (cfg.head_dim == 128) { LAUNCH_PREFILL_QUEST_WHT4(128); }
        else if (cfg.head_dim == 192) { LAUNCH_PREFILL_QUEST_WHT4(192); }
        else if (cfg.head_dim == 256) { LAUNCH_PREFILL_QUEST_WHT4(256); }
        else if (cfg.head_dim == 320) { LAUNCH_PREFILL_QUEST_WHT4(320); }
        else if (cfg.head_dim == 512) { LAUNCH_PREFILL_QUEST_WHT4(512); }
        #undef LAUNCH_PREFILL_QUEST_WHT4
        return;
    }

    prefill_full_blocks_host_and_index_kernel<IN_T><<<grid_full, 256, 0, stream>>>(
        reinterpret_cast<const IN_T*>(k_dev),
        reinterpret_cast<const IN_T*>(v_dev),
        cpu_k_dev,
        cpu_v_dev,
        cpu_k_scale_dev,
        cpu_v_scale_dev,
        st.idx_k_min,
        st.idx_k_max,
        st.idx_k_min_scale,
        st.idx_k_max_scale,
        cfg.n_head_kv,
        cfg.max_blocks(),
        cpu_M,
        cfg.block_size,
        cfg.head_dim,
        in_head_stride,
        in_tok_stride,
        in_off,
        b_first,
        cpu_b_first,
        n_full,
        st.retrieval_head_mask
    );
}

template <typename HOT_T, typename IN_T>
inline void dispatch_prefill_populate(
    const OasisGgmlConfig& cfg,
    OasisGgmlLayerState& st,
    const void* k_dev,
    const void* v_dev,
    int64_t in_head_stride,
    int64_t in_tok_stride,
    int32_t in_off,
    int32_t b_first,
    int32_t n_full,
    int32_t final_n_blks,
    int32_t trail,
    cudaStream_t stream
) {
    prefill_populate_hot_slab_kernel<HOT_T, IN_T><<<static_cast<unsigned int>(cfg.n_head_kv), 256, 0, stream>>>(
        reinterpret_cast<const IN_T*>(k_dev),
        reinterpret_cast<const IN_T*>(v_dev),
        reinterpret_cast<HOT_T*>(st.hot_k),
        reinterpret_cast<HOT_T*>(st.hot_v),
        st.tail_k_min,
        st.tail_k_max,
        st.gpu_to_cpu,
        st.cpu_to_gpu,
        st.last_selected_step,
        cfg.n_head_kv,
        cfg.resident_blocks(),
        cfg.max_blocks(),
        cfg.block_size,
        cfg.head_dim,
        cfg.sink_blocks,
        cfg.sparse_blocks,
        cfg.local_blocks,
        in_head_stride,
        in_tok_stride,
        cfg.hot_head_stride(),
        cfg.hot_slot_stride(),
        cfg.hot_tok_stride(),
        in_off,
        b_first,
        n_full,
        final_n_blks,
        trail,
        st.step,
        st.retrieval_head_mask,
        cfg.effective_local_only_blocks()
    );
}

template <typename Q_T>
inline void dispatch_quest_score(
    const OasisGgmlConfig& cfg,
    const OasisGgmlLayerState& st,
    const void* q_dev,
    float* scores_out_dev,
    int32_t elig_start,
    int32_t elig_end,
    const int32_t* d_seq_len_ptr,
    int32_t gqa_mode,
    cudaStream_t stream
) {
    const int32_t H_q = cfg.n_head_q;
    const int32_t H_kv = cfg.n_head_kv;
    const int32_t M = cfg.max_blocks();
    const int32_t B = cfg.block_size;
    const int32_t D = cfg.head_dim;
    const int32_t G = H_q / H_kv;
    const dim3 grid(static_cast<unsigned int>((M + 31) / 32), static_cast<unsigned int>(H_kv));
    const dim3 block(256);
    const Q_T* qp = reinterpret_cast<const Q_T*>(q_dev);

    if (D == 256 && G <= 8) {
        quest_score_int8_fast_kernel<Q_T, 256><<<grid, block, 0, stream>>>(
            qp, st.idx_k_min, st.idx_k_max, st.idx_k_min_scale, st.idx_k_max_scale,
            scores_out_dev, H_q, H_kv, M, B, cfg.local_blocks, elig_start, elig_end,
            d_seq_len_ptr, cfg.quest_alpha, gqa_mode, st.retrieval_head_mask
        );
    } else if (D == 128 && G <= 16) {
        quest_score_int8_fast_kernel<Q_T, 128><<<grid, block, 0, stream>>>(
            qp, st.idx_k_min, st.idx_k_max, st.idx_k_min_scale, st.idx_k_max_scale,
            scores_out_dev, H_q, H_kv, M, B, cfg.local_blocks, elig_start, elig_end,
            d_seq_len_ptr, cfg.quest_alpha, gqa_mode, st.retrieval_head_mask
        );
    } else {
        quest_score_int8_general_kernel<Q_T><<<grid, block, 0, stream>>>(
            qp, st.idx_k_min, st.idx_k_max, st.idx_k_min_scale, st.idx_k_max_scale,
            scores_out_dev, H_q, H_kv, M, B, cfg.local_blocks, D, elig_start, elig_end,
            d_seq_len_ptr, cfg.quest_alpha, gqa_mode, st.retrieval_head_mask
        );
    }
}

template <typename Q_T>
inline void dispatch_sphere_score(
    const OasisGgmlConfig& cfg,
    const OasisGgmlLayerState& st,
    const float* d_wht_signs,
    const void* q_dev,
    float* scores_out_dev,
    int32_t elig_start,
    int32_t elig_end,
    const int32_t* d_seq_len_ptr,
    int32_t gqa_mode,
    cudaStream_t stream
) {
    const int32_t H_q = cfg.n_head_q;
    const int32_t H_kv = cfg.n_head_kv;
    const int32_t M = cfg.max_blocks();
    const int32_t B = cfg.block_size;
    const int32_t D = cfg.head_dim;
    const dim3 grid(static_cast<unsigned int>((M + 63) / 64), static_cast<unsigned int>(H_kv));
    const dim3 block(256);
    const Q_T* qp = reinterpret_cast<const Q_T*>(q_dev);
    const __half* radii_h = reinterpret_cast<const __half*>(st.sphere_radii);

    #define LAUNCH_SPHERE_SCORE(D_CONST)                                                    \
        sphere_score_blocks_int4_kernel<Q_T, D_CONST><<<grid, block, 0, stream>>>(          \
            qp, st.sphere_packed, st.sphere_scale, radii_h, d_wht_signs, scores_out_dev,    \
            H_q, H_kv, M, B, cfg.local_blocks, cfg.rope_dim, elig_start, elig_end,          \
            d_seq_len_ptr, cfg.sphere_beta, gqa_mode, st.retrieval_head_mask)

    if (D == 64) {
        LAUNCH_SPHERE_SCORE(64);
    } else if (D == 128) {
        LAUNCH_SPHERE_SCORE(128);
    } else if (D == 192) {
        LAUNCH_SPHERE_SCORE(192);
    } else if (D == 256) {
        LAUNCH_SPHERE_SCORE(256);
    } else if (D == 320) {
        LAUNCH_SPHERE_SCORE(320);
    } else if (D == 512) {
        LAUNCH_SPHERE_SCORE(512);
    }
    #undef LAUNCH_SPHERE_SCORE
}

template <typename F>
inline void dispatch_uva_gather(
    const OasisGgmlConfig& cfg,
    OasisGgmlLayerState& st,
    const float* d_wht_signs,
    int32_t eff_cap,
    cudaStream_t stream
) {
    if (eff_cap <= 0) return;
    dim3 gather_grid(static_cast<unsigned int>(cfg.n_head_kv * eff_cap));
    if (cfg.host_quant == OasisHostQuantMode::WHT_INT4) {
        #define LAUNCH_UVA_GATHER_WHT4(D_CONST)                                                \
            uva_gather_hot_slab_wht_int4_kernel<F, D_CONST><<<gather_grid, 256, 0, stream>>>(  \
                st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale,  \
                d_wht_signs, reinterpret_cast<F*>(st.hot_k), reinterpret_cast<F*>(st.hot_v),   \
                st.src_cpu_blocks, st.dst_gpu_slots, st.admit_valid,                           \
                cfg.n_head_kv, eff_cap, cfg.max_blocks(), cfg.resident_blocks(),               \
                cfg.block_size, cfg.hot_head_stride(), cfg.hot_slot_stride(), cfg.hot_tok_stride())
        if (cfg.head_dim == 64)       { LAUNCH_UVA_GATHER_WHT4(64); }
        else if (cfg.head_dim == 128) { LAUNCH_UVA_GATHER_WHT4(128); }
        else if (cfg.head_dim == 192) { LAUNCH_UVA_GATHER_WHT4(192); }
        else if (cfg.head_dim == 256) { LAUNCH_UVA_GATHER_WHT4(256); }
        else if (cfg.head_dim == 320) { LAUNCH_UVA_GATHER_WHT4(320); }
        else if (cfg.head_dim == 512) { LAUNCH_UVA_GATHER_WHT4(512); }
        #undef LAUNCH_UVA_GATHER_WHT4
        return;
    }
    uva_gather_hot_slab_int8_kernel<F><<<gather_grid, 256, 0, stream>>>(
        st.dev_host_k_i8,
        st.dev_host_v_i8,
        st.dev_host_k_scale,
        st.dev_host_v_scale,
        reinterpret_cast<F*>(st.hot_k),
        reinterpret_cast<F*>(st.hot_v),
        st.src_cpu_blocks,
        st.dst_gpu_slots,
        st.admit_valid,
        cfg.n_head_kv,
        eff_cap,
        cfg.max_blocks(),
        cfg.resident_blocks(),
        cfg.block_size,
        cfg.head_dim,
        cfg.hot_head_stride(),
        cfg.hot_slot_stride(),
        cfg.hot_tok_stride()
    );
}

template <typename F>
inline void dispatch_staged_gather(
    const OasisGgmlConfig& cfg,
    OasisGgmlLayerState& st,
    const float* d_wht_signs,
    const int8_t* stage_k,
    const int8_t* stage_v,
    const float* stage_k_scale,
    const float* stage_v_scale,
    const int32_t* task_h,
    const int32_t* task_dst_slot,
    int32_t n_valid,
    cudaStream_t stream
) {
    if (n_valid <= 0) return;
    if (cfg.host_quant == OasisHostQuantMode::WHT_INT4) {
        #define LAUNCH_STAGED_GATHER_WHT4(D_CONST)                                             \
            staged_gather_hot_slab_wht_int4_kernel<F, D_CONST><<<static_cast<unsigned int>(n_valid), 256, 0, stream>>>( \
                stage_k, stage_v, stage_k_scale, stage_v_scale, d_wht_signs,                   \
                task_h, task_dst_slot, reinterpret_cast<F*>(st.hot_k), reinterpret_cast<F*>(st.hot_v), \
                n_valid, cfg.n_head_kv, cfg.resident_blocks(), cfg.block_size,                 \
                cfg.hot_head_stride(), cfg.hot_slot_stride(), cfg.hot_tok_stride())
        if (cfg.head_dim == 64)       { LAUNCH_STAGED_GATHER_WHT4(64); }
        else if (cfg.head_dim == 128) { LAUNCH_STAGED_GATHER_WHT4(128); }
        else if (cfg.head_dim == 192) { LAUNCH_STAGED_GATHER_WHT4(192); }
        else if (cfg.head_dim == 256) { LAUNCH_STAGED_GATHER_WHT4(256); }
        else if (cfg.head_dim == 320) { LAUNCH_STAGED_GATHER_WHT4(320); }
        else if (cfg.head_dim == 512) { LAUNCH_STAGED_GATHER_WHT4(512); }
        #undef LAUNCH_STAGED_GATHER_WHT4
        return;
    }
    staged_gather_hot_slab_int8_kernel<F><<<static_cast<unsigned int>(n_valid), 256, 0, stream>>>(
        stage_k,
        stage_v,
        stage_k_scale,
        stage_v_scale,
        task_h,
        task_dst_slot,
        reinterpret_cast<F*>(st.hot_k),
        reinterpret_cast<F*>(st.hot_v),
        n_valid,
        cfg.n_head_kv,
        cfg.resident_blocks(),
        cfg.block_size,
        cfg.head_dim,
        cfg.hot_head_stride(),
        cfg.hot_slot_stride(),
        cfg.hot_tok_stride()
    );
}

template <typename HOT_T>
inline void dispatch_dequant_prefix_tile(
    const OasisGgmlConfig& cfg,
    const float* d_wht_signs,
    const int8_t* tile_k_i8,
    const int8_t* tile_v_i8,
    const float* tile_k_scale,
    const float* tile_v_scale,
    int32_t tile_n_blks,
    int32_t tile_tok_start,
    int32_t total_kv_len,
    void* dst_k_dev,
    void* dst_v_dev,
    cudaStream_t stream
) {
    if (cfg.host_quant == OasisHostQuantMode::WHT_INT4) {
        const int64_t total_toks = static_cast<int64_t>(cfg.n_head_kv) * tile_n_blks * cfg.block_size;
        if (total_toks <= 0) return;
        const unsigned int blocks = static_cast<unsigned int>(
            std::min<int64_t>((total_toks + 7) / 8, 65535));
        #define LAUNCH_DEQUANT_TILE_WHT4(D_CONST)                                              \
            dequant_prefix_tile_wht_int4_to_scratch_kernel<HOT_T, D_CONST><<<blocks, 256, 0, stream>>>( \
                tile_k_i8, tile_v_i8, tile_k_scale, tile_v_scale, d_wht_signs,                 \
                reinterpret_cast<HOT_T*>(dst_k_dev), reinterpret_cast<HOT_T*>(dst_v_dev),      \
                cfg.n_head_kv, tile_n_blks, tile_tok_start, cfg.block_size, total_kv_len)
        if (cfg.head_dim == 64)       { LAUNCH_DEQUANT_TILE_WHT4(64); }
        else if (cfg.head_dim == 128) { LAUNCH_DEQUANT_TILE_WHT4(128); }
        else if (cfg.head_dim == 192) { LAUNCH_DEQUANT_TILE_WHT4(192); }
        else if (cfg.head_dim == 256) { LAUNCH_DEQUANT_TILE_WHT4(256); }
        else if (cfg.head_dim == 320) { LAUNCH_DEQUANT_TILE_WHT4(320); }
        else if (cfg.head_dim == 512) { LAUNCH_DEQUANT_TILE_WHT4(512); }
        #undef LAUNCH_DEQUANT_TILE_WHT4
        return;
    }
    const int64_t total_elems = static_cast<int64_t>(cfg.n_head_kv) * tile_n_blks * cfg.block_size * cfg.head_dim;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>(
        std::min<int64_t>((total_elems + threads - 1) / threads, 65535));
    dequant_prefix_tile_to_scratch_kernel<HOT_T><<<blocks, threads, 0, stream>>>(
        tile_k_i8,
        tile_v_i8,
        tile_k_scale,
        tile_v_scale,
        reinterpret_cast<HOT_T*>(dst_k_dev),
        reinterpret_cast<HOT_T*>(dst_v_dev),
        cfg.n_head_kv,
        tile_n_blks,
        tile_tok_start,
        cfg.block_size,
        cfg.head_dim,
        total_kv_len
    );
}

template <typename HOT_T, typename IN_T>
inline void dispatch_materialize_tail_and_cur(
    const OasisGgmlConfig& cfg,
    const OasisGgmlLayerState& st,
    const IN_T* k_cur,
    const IN_T* v_cur,
    int32_t full_prefix_tokens,
    int32_t start_pos,
    int32_t n_tokens,
    int32_t total_kv_len,
    int32_t open_slot,
    int64_t in_head_stride,
    int64_t in_tok_stride,
    void* dst_k_dev,
    void* dst_v_dev,
    cudaStream_t stream
) {
    const int32_t rem_tokens = total_kv_len - full_prefix_tokens;
    if (rem_tokens <= 0) return;
    const int64_t total_elems = static_cast<int64_t>(cfg.n_head_kv) * rem_tokens * cfg.head_dim;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>(
        std::min<int64_t>((total_elems + threads - 1) / threads, 65535));
    materialize_tail_and_cur_kernel<HOT_T, IN_T><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const HOT_T*>(st.hot_k),
        reinterpret_cast<const HOT_T*>(st.hot_v),
        k_cur,
        v_cur,
        reinterpret_cast<HOT_T*>(dst_k_dev),
        reinterpret_cast<HOT_T*>(dst_v_dev),
        cfg.n_head_kv,
        cfg.head_dim,
        full_prefix_tokens,
        start_pos,
        n_tokens,
        total_kv_len,
        open_slot,
        cfg.hot_head_stride(),
        cfg.hot_slot_stride(),
        cfg.hot_tok_stride(),
        in_head_stride,
        in_tok_stride
    );
}

template <typename F>
inline void dispatch_reseed_uva(
    const OasisGgmlConfig& cfg,
    OasisGgmlLayerState& st,
    const float* d_wht_signs,
    int32_t max_valid_blk,
    cudaStream_t stream
) {
    dim3 grid(static_cast<unsigned int>(cfg.resident_blocks()), static_cast<unsigned int>(cfg.n_head_kv));
    if (cfg.host_quant == OasisHostQuantMode::WHT_INT4) {
        #define LAUNCH_RESEED_UVA_WHT4(D_CONST)                                                \
            reseed_hot_slab_uva_wht_int4_kernel<F, D_CONST><<<grid, 256, 0, stream>>>(         \
                st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale,  \
                d_wht_signs, st.gpu_to_cpu, reinterpret_cast<F*>(st.hot_k), reinterpret_cast<F*>(st.hot_v), \
                cfg.n_head_kv, cfg.max_blocks(), max_valid_blk, cfg.resident_blocks(),         \
                cfg.block_size, cfg.hot_head_stride(), cfg.hot_slot_stride(), cfg.hot_tok_stride())
        if (cfg.head_dim == 64)       { LAUNCH_RESEED_UVA_WHT4(64); }
        else if (cfg.head_dim == 128) { LAUNCH_RESEED_UVA_WHT4(128); }
        else if (cfg.head_dim == 192) { LAUNCH_RESEED_UVA_WHT4(192); }
        else if (cfg.head_dim == 256) { LAUNCH_RESEED_UVA_WHT4(256); }
        else if (cfg.head_dim == 320) { LAUNCH_RESEED_UVA_WHT4(320); }
        else if (cfg.head_dim == 512) { LAUNCH_RESEED_UVA_WHT4(512); }
        #undef LAUNCH_RESEED_UVA_WHT4
        return;
    }
    reseed_hot_slab_uva_kernel<F><<<grid, 256, 0, stream>>>(
        st.dev_host_k_i8,
        st.dev_host_v_i8,
        st.dev_host_k_scale,
        st.dev_host_v_scale,
        st.gpu_to_cpu,
        reinterpret_cast<F*>(st.hot_k),
        reinterpret_cast<F*>(st.hot_v),
        cfg.n_head_kv,
        cfg.max_blocks(),
        max_valid_blk,
        cfg.resident_blocks(),
        cfg.block_size,
        cfg.head_dim,
        cfg.hot_head_stride(),
        cfg.hot_slot_stride(),
        cfg.hot_tok_stride()
    );
}

template <typename F>
inline void dispatch_truncate_open_slot(
    const OasisGgmlConfig& cfg,
    OasisGgmlLayerState& st,
    int32_t open_slot,
    int32_t open_valid,
    cudaStream_t stream
) {
    truncate_open_slot_and_recompute_tail_kernel<F><<<static_cast<unsigned int>(cfg.n_head_kv), 256, 0, stream>>>(
        reinterpret_cast<F*>(st.hot_k),
        reinterpret_cast<F*>(st.hot_v),
        st.tail_k_min,
        st.tail_k_max,
        cfg.n_head_kv,
        cfg.block_size,
        cfg.head_dim,
        cfg.hot_head_stride(),
        cfg.hot_slot_stride(),
        cfg.hot_tok_stride(),
        open_slot,
        open_valid
    );
}

template <typename HOT_T, typename IN_T>
inline void dispatch_prefill_materialize(
    const OasisGgmlConfig& cfg,
    const OasisGgmlLayerState& st,
    const float* d_wht_signs,
    const IN_T* k_cur,
    const IN_T* v_cur,
    int32_t start_pos,
    int32_t n_tokens,
    int32_t total_kv_len,
    int32_t full_prefix_tokens,
    int32_t open_slot,
    int64_t in_head_stride,
    int64_t in_tok_stride,
    void* dst_k_dev,
    void* dst_v_dev,
    cudaStream_t stream
) {
    if (cfg.host_quant == OasisHostQuantMode::WHT_INT4) {
        if (full_prefix_tokens > 0) {
            const int64_t total_toks = static_cast<int64_t>(cfg.n_head_kv) * full_prefix_tokens;
            const unsigned int blocks = static_cast<unsigned int>(
                std::min<int64_t>((total_toks + 7) / 8, 65535));
            #define LAUNCH_DEQUANT_UVA_WHT4(D_CONST)                                           \
                dequant_prefix_uva_wht_int4_to_scratch_kernel<HOT_T, D_CONST><<<blocks, 256, 0, stream>>>( \
                    st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale, \
                    d_wht_signs, reinterpret_cast<HOT_T*>(dst_k_dev), reinterpret_cast<HOT_T*>(dst_v_dev), \
                    cfg.n_head_kv, cfg.max_blocks(), cfg.block_size, full_prefix_tokens, total_kv_len)
            if (cfg.head_dim == 64)       { LAUNCH_DEQUANT_UVA_WHT4(64); }
            else if (cfg.head_dim == 128) { LAUNCH_DEQUANT_UVA_WHT4(128); }
            else if (cfg.head_dim == 192) { LAUNCH_DEQUANT_UVA_WHT4(192); }
            else if (cfg.head_dim == 256) { LAUNCH_DEQUANT_UVA_WHT4(256); }
            else if (cfg.head_dim == 320) { LAUNCH_DEQUANT_UVA_WHT4(320); }
            else if (cfg.head_dim == 512) { LAUNCH_DEQUANT_UVA_WHT4(512); }
            #undef LAUNCH_DEQUANT_UVA_WHT4
        }
        dispatch_materialize_tail_and_cur<HOT_T, IN_T>(
            cfg, st, k_cur, v_cur, full_prefix_tokens, start_pos, n_tokens,
            total_kv_len, open_slot, in_head_stride, in_tok_stride, dst_k_dev, dst_v_dev, stream);
        return;
    }
    const int64_t total_elems = static_cast<int64_t>(cfg.n_head_kv) * total_kv_len * cfg.head_dim;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>(
        std::min<int64_t>((total_elems + threads - 1) / threads, 65535));
    materialize_full_prefix_and_append_cur_kernel<HOT_T, IN_T><<<blocks, threads, 0, stream>>>(
        st.dev_host_k_i8,
        st.dev_host_v_i8,
        st.dev_host_k_scale,
        st.dev_host_v_scale,
        reinterpret_cast<const HOT_T*>(st.hot_k),
        reinterpret_cast<const HOT_T*>(st.hot_v),
        k_cur,
        v_cur,
        reinterpret_cast<HOT_T*>(dst_k_dev),
        reinterpret_cast<HOT_T*>(dst_v_dev),
        cfg.n_head_kv,
        cfg.max_blocks(),
        cfg.block_size,
        cfg.head_dim,
        start_pos,
        n_tokens,
        total_kv_len,
        full_prefix_tokens,
        open_slot,
        cfg.hot_head_stride(),
        cfg.hot_slot_stride(),
        cfg.hot_tok_stride(),
        in_head_stride,
        in_tok_stride
    );
}

inline bool validate_config(const OasisGgmlConfig& cfg, std::string& err) {
    if (cfg.n_full_layers <= 0) {
        err = "n_full_layers must be > 0";
        return false;
    }
    if (cfg.n_head_kv <= 0 || cfg.n_head_q <= 0 || (cfg.n_head_q % cfg.n_head_kv) != 0) {
        err = "n_head_q must be a positive multiple of n_head_kv";
        return false;
    }
    if (cfg.head_dim < 16 || cfg.head_dim > 2048) {
        err = "head_dim must be in [16, 2048]";
        return false;
    }
    if (cfg.block_size <= 0) {
        err = "block_size must be > 0";
        return false;
    }
    if (cfg.sink_blocks < 0 || cfg.sparse_blocks < 0 || cfg.local_blocks < 1) {
        err = "sink_blocks >= 0, sparse_blocks >= 0, local_blocks >= 1 required";
        return false;
    }
    if (cfg.sparse_blocks > kMaxSparseSlots) {
        err = "sparse_blocks exceeds max supported (2048)";
        return false;
    }
    const int64_t res_blocks64 =
        static_cast<int64_t>(cfg.sink_blocks) +
        static_cast<int64_t>(cfg.sparse_blocks) +
        static_cast<int64_t>(cfg.local_blocks);
    const int64_t blk64_top = static_cast<int64_t>(cfg.block_size);
    if (res_blocks64 <= 0 || res_blocks64 > INT32_MAX ||
        res_blocks64 > static_cast<int64_t>(INT32_MAX) / blk64_top) {
        err = "resident_blocks * block_size overflows int32";
        return false;
    }
    if (cfg.max_seq_len <= 0) {
        err = "max_seq_len must accommodate at least resident_blocks * block_size tokens";
        return false;
    }
    const int64_t max_blocks64 =
        (static_cast<int64_t>(cfg.max_seq_len) + blk64_top - 1LL) / blk64_top;
    if (max_blocks64 > INT32_MAX || max_blocks64 < res_blocks64) {
        err = "max_seq_len must accommodate at least resident_blocks * block_size tokens";
        return false;
    }
    if (cfg.transfer_cap_c < 0 || cfg.transfer_cap_c > kMaxTransferCap) {
        err = "transfer_cap_c must be in [0, 64]";
        return false;
    }
    if (!std::isfinite(cfg.quest_alpha) || cfg.quest_alpha < 0.0f || cfg.quest_alpha > 1.0f) {
        err = "quest_alpha must be finite and in [0.0, 1.0]";
        return false;
    }
    if (cfg.index_mode != OasisIndexMode::QUEST_INT8 &&
        cfg.index_mode != OasisIndexMode::SPHERE_INT4) {
        err = "index_mode must be QUEST_INT8 or SPHERE_INT4";
        return false;
    }
    if (cfg.host_quant != OasisHostQuantMode::INT8 &&
        cfg.host_quant != OasisHostQuantMode::WHT_INT4) {
        err = "host_quant must be INT8 or WHT_INT4";
        return false;
    }
    if (cfg.index_mode == OasisIndexMode::SPHERE_INT4) {
        if (!is_supported_sphere_dim(cfg.head_dim)) {
            err = "SphereIndex INT4 WHT requires head_dim in {64, 128, 192, 256, 320, 512}";
            return false;
        }
        if (!std::isfinite(cfg.sphere_beta) || cfg.sphere_beta < 0.0f) {
            err = "sphere_beta must be finite and >= 0.0";
            return false;
        }
    }
    if (cfg.host_quant == OasisHostQuantMode::WHT_INT4) {
        if (!is_supported_sphere_dim(cfg.head_dim)) {
            err = "WHT-INT4 host KV compression requires head_dim in {64, 128, 192, 256, 320, 512}";
            return false;
        }
    }
    if (cfg.rope_dim < -1 || cfg.rope_dim > cfg.head_dim) {
        err = "rope_dim must be -1 (auto) or in [0, head_dim]";
        return false;
    }
    if (cfg.kv_dtype != OasisGgmlDType::F16 && cfg.kv_dtype != OasisGgmlDType::BF16) {
        err = "kv_dtype for GPU hot slab must be F16 or BF16 (use *_f32 methods for F32 inputs)";
        return false;
    }
    if (cfg.mask_n_q_pad < 1) {
        err = "mask_n_q_pad must be >= 1";
        return false;
    }
    if (cfg.n_relative_extent < 0) {
        err = "n_relative_extent must be >= 0";
        return false;
    }
    if (cfg.n_relative_extent > 0) {
        if (cfg.has_per_head_mask()) {
            err = "n_relative_extent > 0 requires uniform head occupancy (empty layer_retrieval_head_masks)";
            return false;
        }
        // Keep all tokens with distance < n_relative_extent strictly inside the head-invariant
        // local ring + open block even at open_off == 0: requires (local_blocks - 1) * B + 1 >= extent.
        const int64_t extent64 = static_cast<int64_t>(cfg.n_relative_extent);
        const int64_t blk64    = static_cast<int64_t>(cfg.block_size);
        const int64_t min_local = 1LL + ((extent64 - 1LL + blk64 - 1LL) / blk64);
        if (static_cast<int64_t>(cfg.local_blocks) < min_local) {
            err = "n_relative_extent > 0 requires local_blocks >= 1 + ceil((n_relative_extent - 1) / block_size)";
            return false;
        }
        if (static_cast<int64_t>(cfg.resident_blocks()) <=
            static_cast<int64_t>(cfg.sink_blocks) + static_cast<int64_t>(cfg.local_blocks)) {
            err = "n_relative_extent > 0 requires resident_blocks() > sink_blocks + local_blocks";
            return false;
        }
    }
    if (cfg.device_id < 0) {
        err = "device_id must be >= 0";
        return false;
    }
    if (!cfg.layer_retrieval_head_masks.empty()) {
        if (static_cast<int32_t>(cfg.layer_retrieval_head_masks.size()) != cfg.n_full_layers) {
            err = "layer_retrieval_head_masks must be empty or have length n_full_layers";
            return false;
        }
        if (cfg.n_head_kv > 64) {
            for (uint64_t m : cfg.layer_retrieval_head_masks) {
                if (m != ~0ULL) {
                    err = "layer_retrieval_head_masks: mixed masks require n_head_kv <= 64";
                    return false;
                }
            }
        }
    }
    if (cfg.local_only_window < 0) {
        err = "local_only_window must be >= 0";
        return false;
    }
    if (!cfg.layer_kv_source.empty()) {
        if (static_cast<int32_t>(cfg.layer_kv_source.size()) != cfg.n_full_layers) {
            err = "layer_kv_source must be empty or have length n_full_layers";
            return false;
        }
        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            const int32_t src = cfg.layer_kv_source[static_cast<size_t>(l)];
            if (src < 0 || src > l) {
                err = "layer_kv_source[l] must satisfy 0 <= src <= l";
                return false;
            }
            if (cfg.layer_kv_source[static_cast<size_t>(src)] != src) {
                err = "layer_kv_source cannot chain shared layers (source must own its KV)";
                return false;
            }
            if (!cfg.layer_retrieval_head_masks.empty() && src != l &&
                cfg.layer_retrieval_head_masks[static_cast<size_t>(l)] !=
                    cfg.layer_retrieval_head_masks[static_cast<size_t>(src)]) {
                err = "shared KV layer must share its source layer's retrieval_head_mask";
                return false;
            }
        }
    }
    const bool any_ext = !cfg.external_hot_k.empty() ||
                         !cfg.external_hot_v.empty() ||
                         !cfg.external_attn_mask_f16.empty() ||
                         !cfg.external_hot_rel_pos.empty();
    if (any_ext) {
        if (static_cast<int32_t>(cfg.external_hot_k.size()) != cfg.n_full_layers ||
            static_cast<int32_t>(cfg.external_hot_v.size()) != cfg.n_full_layers) {
            err = "external_hot_k and external_hot_v must have length n_full_layers when provided";
            return false;
        }
        if (cfg.enable_mask &&
            static_cast<int32_t>(cfg.external_attn_mask_f16.size()) != cfg.n_full_layers) {
            err = "external_attn_mask_f16 must have length n_full_layers when enable_mask is true";
            return false;
        }
        if (cfg.n_relative_extent > 0 &&
            static_cast<int32_t>(cfg.external_hot_rel_pos.size()) != cfg.n_full_layers) {
            err = "external_hot_rel_pos must have length n_full_layers when n_relative_extent > 0";
            return false;
        }
        for (int32_t l = 0; l < cfg.n_full_layers; ++l) {
            const size_t idx = static_cast<size_t>(l);
            if (cfg.external_hot_k[idx] == nullptr || cfg.external_hot_v[idx] == nullptr) {
                err = "external_hot_k and external_hot_v entries must be non-null";
                return false;
            }
            if (cfg.enable_mask && cfg.external_attn_mask_f16[idx] == nullptr) {
                err = "external_attn_mask_f16 entries must be non-null when enable_mask is true";
                return false;
            }
            if (cfg.n_relative_extent > 0 && cfg.external_hot_rel_pos[idx] == nullptr) {
                err = "external_hot_rel_pos entries must be non-null when n_relative_extent > 0";
                return false;
            }
        }
    }
    return true;
}

}  // namespace

// ============================================================================
// OasisGgmlPool Implementation
// ============================================================================

OasisGgmlPool::OasisGgmlPool() = default;

OasisGgmlPool::~OasisGgmlPool() {
    destroy();
}

OasisGgmlStatus OasisGgmlPool::set_cuda_error(int cuda_err, const char* context) {
    last_error_ = std::string(context) + ": " +
                  cudaGetErrorString(static_cast<cudaError_t>(cuda_err));
    return OasisGgmlStatus::CUDA_ERROR;
}

OasisGgmlStatus OasisGgmlPool::validate_layer(int32_t layer) const {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= cfg_.n_full_layers) return OasisGgmlStatus::OUT_OF_RANGE;
    return OasisGgmlStatus::OK;
}

void OasisGgmlPool::generate_wht_signs(int32_t head_dim, uint64_t seed, std::vector<float>& out) {
    out.resize(static_cast<size_t>(std::max<int32_t>(0, head_dim)));
    uint64_t z = seed;
    for (int32_t d = 0; d < head_dim; ++d) {
        // Deterministic SplitMix64 stream -> +/-1.0f Rademacher signs
        z += 0x9e3779b97f4a7c15ULL;
        uint64_t x = z;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x = x ^ (x >> 31);
        out[static_cast<size_t>(d)] = (x & 1ULL) ? 1.0f : -1.0f;
    }
}

OasisGgmlMemoryFootprint OasisGgmlPool::estimate_memory_footprint(const OasisGgmlConfig& cfg) noexcept {
    OasisGgmlMemoryFootprint fp{};
    const size_t L = static_cast<size_t>(std::max<int32_t>(0, cfg.n_full_layers));
    const size_t L_own = static_cast<size_t>(std::max<int32_t>(0, cfg.n_kv_owner_layers()));
    const size_t H_q = static_cast<size_t>(std::max<int32_t>(0, cfg.n_head_q));
    const size_t H_kv = static_cast<size_t>(std::max<int32_t>(0, cfg.n_head_kv));
    const size_t D = static_cast<size_t>(std::max<int32_t>(0, cfg.head_dim));
    const size_t B = static_cast<size_t>(std::max<int32_t>(0, cfg.block_size));
    const size_t W = static_cast<size_t>(std::max<int32_t>(0, cfg.resident_blocks()));
    const size_t M = static_cast<size_t>(std::max<int32_t>(0, cfg.max_blocks()));
    const size_t C = static_cast<size_t>(std::max<int32_t>(kMaxTransferCap, cfg.transfer_cap_c));
    const size_t S = static_cast<size_t>(std::max<int32_t>(1, cfg.sparse_blocks));
    const size_t mask_pad = static_cast<size_t>(std::max<int32_t>(1, cfg.mask_n_q_pad));
    const bool is_sphere = (cfg.index_mode == OasisIndexMode::SPHERE_INT4);
    const bool is_wht4 = (cfg.host_quant == OasisHostQuantMode::WHT_INT4);
    const bool need_wht_signs = is_sphere || is_wht4;
    const size_t host_kv_dim = static_cast<size_t>(std::max<int32_t>(0, cfg.host_kv_dim()));

    // GPU hot KV slab: K + V in F16/BF16 (2 bytes) — allocated per logical layer (including shared layers)
    fp.gpu_hot_kv_bytes = L * 2u * H_kv * W * B * D * 2u;

    // GPU index: allocated only for KV-owning layers (shared layers alias their owner's index)
    //   - Quest INT8   : k_min + k_max (int8) + 2x FP32 scales  = (2*D + 8) B/block
    //   - SphereIndex  : packed INT4 (D/2) + FP32 scale + 2x FP16 radii = (D/2 + 8) B/block
    if (is_sphere) {
        fp.gpu_index_bytes = L_own * H_kv * M * ((D / 2u) * sizeof(uint8_t) +
                                                 sizeof(float) +
                                                 2u * sizeof(uint16_t));
    } else {
        fp.gpu_index_bytes = L_own * (2u * H_kv * M * D * sizeof(int8_t) +
                                      2u * H_kv * M * sizeof(float));
    }

    // GPU metadata per layer + owner-only open-tail extrema + shared score scratch
    size_t per_layer_meta =
        sizeof(int32_t) + sizeof(int64_t) +             // d_seq_len, d_step
        H_kv * W * sizeof(int32_t) +                    // gpu_to_cpu
        H_kv * M * sizeof(int32_t) +                    // cpu_to_gpu
        H_kv * W * sizeof(int64_t) +                    // last_selected_step
        2u * H_kv * C * sizeof(int32_t) +               // src_cpu_blocks, dst_gpu_slots
        H_kv * C * sizeof(uint8_t) +                    // admit_valid
        H_kv * S * sizeof(int32_t) +                    // topk_blocks
        sizeof(uint64_t) +                              // admitted_counter
        H_q * D * sizeof(float);                        // q_staging (sized for F32/F16/BF16)
    if (cfg.enable_mask) {
        const size_t mask_heads = static_cast<size_t>(std::max<int32_t>(1, cfg.mask_head_count()));
        per_layer_meta += mask_heads * mask_pad * W * B * sizeof(uint16_t);
    }
    if (cfg.n_relative_extent > 0) {
        per_layer_meta += W * B * sizeof(int32_t);
    }
    const size_t tail_extrema_bytes = is_sphere ? 0u : (L_own * 2u * H_kv * D * sizeof(float));
    fp.gpu_metadata_bytes = L * per_layer_meta + tail_extrema_bytes + H_kv * M * sizeof(float) +
                            (need_wht_signs ? (D * sizeof(float)) : 0u);
    fp.gpu_total_bytes = fp.gpu_hot_kv_bytes + fp.gpu_index_bytes + fp.gpu_metadata_bytes;

    // Pinned host KV tier: allocated only for KV-owning layers (shared layers alias their owner's host tier)
    fp.host_pinned_kv_bytes = L_own * (2u * H_kv * M * B * host_kv_dim * sizeof(int8_t) +
                                       2u * H_kv * M * B * sizeof(float));
    return fp;
}

OasisGgmlMemoryFootprint OasisGgmlPool::memory_footprint() const noexcept {
    return estimate_memory_footprint(cfg_);
}

OasisGgmlStatus OasisGgmlPool::init(const OasisGgmlConfig& cfg) {
    destroy();
    last_error_.clear();

    if (!validate_config(cfg, last_error_)) {
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(init)");

    // Determine whether to attempt zero-copy UVA (cudaHostAllocMapped) or use non-UVA
    // pinned-staging fallback (cudaHostAllocDefault + cudaMemcpyAsync).
    cudaDeviceProp prop{};
    cudaError_t err = cudaGetDeviceProperties(&prop, cfg.device_id);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaGetDeviceProperties");

    const char* env_disable_uva = std::getenv("OASISKV_DISABLE_UVA");
    const bool force_no_uva = (env_disable_uva != nullptr &&
                               env_disable_uva[0] != '\0' &&
                               std::strcmp(env_disable_uva, "0") != 0);
    use_uva_ = (!force_no_uva && prop.canMapHostMemory != 0);

    cfg_ = cfg;
    if (cfg_.rope_dim < 0) {
        cfg_.rope_dim = cfg_.head_dim;
    }
    owns_hot_slabs_ = cfg_.external_hot_k.empty();

    // Create dedicated non-blocking background stream and capture-join event for async lookahead
    err = cudaStreamCreateWithFlags(&bg_stream_, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        destroy();
        return set_cuda_error(err, "cudaStreamCreateWithFlags");
    }
    err = cudaEventCreateWithFlags(&capture_join_event_, cudaEventDisableTiming);
    if (err != cudaSuccess) {
        destroy();
        return set_cuda_error(err, "cudaEventCreate(capture_join_event)");
    }

    const int64_t H_q = cfg_.n_head_q;
    const int64_t H_kv = cfg_.n_head_kv;
    const int64_t D = cfg_.head_dim;
    const int64_t B = cfg_.block_size;
    const int64_t W = cfg_.resident_blocks();
    const int64_t M = cfg_.max_blocks();
    const int64_t C = std::max<int64_t>(kMaxTransferCap, cfg_.transfer_cap_c);
    const int64_t S = std::max<int64_t>(1, cfg_.sparse_blocks);
    const int64_t mask_pad = cfg_.mask_n_q_pad;
    const bool is_sphere = (cfg_.index_mode == OasisIndexMode::SPHERE_INT4);
    const bool need_wht_signs = is_sphere || (cfg_.host_quant == OasisHostQuantMode::WHT_INT4);
    const int64_t HK_DIM = cfg_.host_kv_dim();

    // Shared FP32 score scratch on bg_stream (bg_stream executes layers serially in FIFO order)
    err = cudaMalloc(&shared_scores_scratch_, static_cast<size_t>(H_kv * M) * sizeof(float));
    if (err != cudaSuccess) {
        destroy();
        return set_cuda_error(err, "cudaMalloc(shared_scores_scratch)");
    }

    // Deterministic WHT +/-1 sign vector on GPU (shared across all layers for SphereIndex and/or WHT-INT4)
    if (need_wht_signs) {
        std::vector<float> h_signs;
        generate_wht_signs(cfg_.head_dim, cfg_.wht_seed, h_signs);
        err = cudaMalloc(&d_wht_signs_, static_cast<size_t>(D) * sizeof(float));
        if (err != cudaSuccess) {
            destroy();
            return set_cuda_error(err, "cudaMalloc(d_wht_signs)");
        }
        err = cudaMemcpy(d_wht_signs_, h_signs.data(), static_cast<size_t>(D) * sizeof(float), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            destroy();
            return set_cuda_error(err, "cudaMemcpy(d_wht_signs)");
        }
    }

    layers_.resize(static_cast<size_t>(cfg_.n_full_layers));

    const int64_t mask_heads = cfg_.mask_head_count();
    const size_t hot_bytes = static_cast<size_t>(cfg_.hot_slab_bytes());
    const size_t mask_bytes = static_cast<size_t>(mask_heads * mask_pad * W * B) * sizeof(uint16_t);
    const size_t rel_pos_bytes = static_cast<size_t>(W * B) * sizeof(int32_t);
    const size_t host_kv_bytes = static_cast<size_t>(H_kv * M * B * HK_DIM) * sizeof(int8_t);
    const size_t host_scale_bytes = static_cast<size_t>(H_kv * M * B) * sizeof(float);
    const size_t idx_kv_bytes = static_cast<size_t>(H_kv * M * D) * sizeof(int8_t);
    const size_t idx_scale_bytes = static_cast<size_t>(H_kv * M) * sizeof(float);
    const size_t sphere_packed_bytes = static_cast<size_t>(H_kv * M * (D / 2)) * sizeof(uint8_t);
    const size_t sphere_scale_bytes = static_cast<size_t>(H_kv * M) * sizeof(float);
    const size_t sphere_radii_bytes = static_cast<size_t>(H_kv * M * 2) * sizeof(uint16_t);
    const size_t tail_bytes = static_cast<size_t>(H_kv * D) * sizeof(float);
    const size_t q_staging_bytes = static_cast<size_t>(H_q * D) * sizeof(float);

    auto alloc_gpu = [&](void** ptr, size_t bytes, const char* name) -> bool {
        cudaError_t e = cudaMalloc(ptr, bytes);
        if (e != cudaSuccess) {
            set_cuda_error(e, name);
            return false;
        }
        return true;
    };

    auto alloc_pinned_default = [&](void** host_ptr, size_t bytes, const char* name) -> bool {
        cudaError_t e = cudaHostAlloc(host_ptr, bytes, cudaHostAllocDefault);
        if (e != cudaSuccess) {
            set_cuda_error(e, name);
            return false;
        }
        return true;
    };

    // Populate kv_source_layer before any allocations so cleanup/fallback always knows ownership.
    for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
        layers_[static_cast<size_t>(l)].kv_source_layer = cfg_.kv_source_layer(l);
    }

    auto free_all_layer_host_tiers = [&]() {
        for (int32_t l = 0; l < static_cast<int32_t>(layers_.size()); ++l) {
            auto& st = layers_[static_cast<size_t>(l)];
            if (st.kv_source_layer == l) {
                if (st.host_k_i8)    { (void) cudaFreeHost(st.host_k_i8); }
                if (st.host_v_i8)    { (void) cudaFreeHost(st.host_v_i8); }
                if (st.host_k_scale) { (void) cudaFreeHost(st.host_k_scale); }
                if (st.host_v_scale) { (void) cudaFreeHost(st.host_v_scale); }
            }
            st.host_k_i8 = nullptr;
            st.host_v_i8 = nullptr;
            st.host_k_scale = nullptr;
            st.host_v_scale = nullptr;
            st.dev_host_k_i8 = nullptr;
            st.dev_host_v_i8 = nullptr;
            st.dev_host_k_scale = nullptr;
            st.dev_host_v_scale = nullptr;
        }
    };

    // Step 1: Allocate pinned host INT8 KV tier for owning layers; shared layers alias their owner.
    // Try zero-copy UVA (cudaHostAllocMapped) first; if any layer fails (e.g. vGPU/haishare 256 MB
    // DEVICEMAP cap), release partial mapped allocations and transparently fall back to cudaHostAllocDefault.
    if (use_uva_) {
        bool uva_ok = true;
        cudaError_t uva_err = cudaSuccess;
        auto try_uva = [&](void** host_ptr, void** dev_ptr, size_t bytes) -> bool {
            cudaError_t e = cudaHostAlloc(host_ptr, bytes, cudaHostAllocMapped);
            if (e != cudaSuccess) {
                uva_err = e;
                return false;
            }
            e = cudaHostGetDevicePointer(dev_ptr, *host_ptr, 0);
            if (e != cudaSuccess) {
                uva_err = e;
                return false;
            }
            return true;
        };
        for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
            auto& st = layers_[static_cast<size_t>(l)];
            if (st.kv_source_layer != l) {
                const auto& src = layers_[static_cast<size_t>(st.kv_source_layer)];
                st.host_k_i8        = src.host_k_i8;
                st.host_v_i8        = src.host_v_i8;
                st.host_k_scale     = src.host_k_scale;
                st.host_v_scale     = src.host_v_scale;
                st.dev_host_k_i8    = src.dev_host_k_i8;
                st.dev_host_v_i8    = src.dev_host_v_i8;
                st.dev_host_k_scale = src.dev_host_k_scale;
                st.dev_host_v_scale = src.dev_host_v_scale;
                continue;
            }
            if (!try_uva(reinterpret_cast<void**>(&st.host_k_i8),
                         reinterpret_cast<void**>(&st.dev_host_k_i8), host_kv_bytes) ||
                !try_uva(reinterpret_cast<void**>(&st.host_v_i8),
                         reinterpret_cast<void**>(&st.dev_host_v_i8), host_kv_bytes) ||
                !try_uva(reinterpret_cast<void**>(&st.host_k_scale),
                         reinterpret_cast<void**>(&st.dev_host_k_scale), host_scale_bytes) ||
                !try_uva(reinterpret_cast<void**>(&st.host_v_scale),
                         reinterpret_cast<void**>(&st.dev_host_v_scale), host_scale_bytes)) {
                uva_ok = false;
                break;
            }
        }
        if (!uva_ok) {
            std::fprintf(stderr,
                "[OasisKV] cudaHostAllocMapped failed (%s); falling back to non-UVA cudaHostAllocDefault + GPU staging\n",
                cudaGetErrorString(uva_err));
            free_all_layer_host_tiers();
            (void)cudaGetLastError();  // clear sticky error before fallback allocation
            use_uva_ = false;
        }
    }

    if (!use_uva_) {
        for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
            auto& st = layers_[static_cast<size_t>(l)];
            if (st.kv_source_layer != l) {
                const auto& src = layers_[static_cast<size_t>(st.kv_source_layer)];
                st.host_k_i8    = src.host_k_i8;
                st.host_v_i8    = src.host_v_i8;
                st.host_k_scale = src.host_k_scale;
                st.host_v_scale = src.host_v_scale;
                continue;
            }
            if (!alloc_pinned_default(reinterpret_cast<void**>(&st.host_k_i8), host_kv_bytes, "cudaHostAlloc(host_k_i8)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&st.host_v_i8), host_kv_bytes, "cudaHostAlloc(host_v_i8)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&st.host_k_scale), host_scale_bytes, "cudaHostAlloc(host_k_scale)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&st.host_v_scale), host_scale_bytes, "cudaHostAlloc(host_v_scale)")) {
                destroy();
                return OasisGgmlStatus::CUDA_ERROR;
            }
        }

        // Allocate double-buffered [2] async pinned-host + GPU staging ring shared across layers
        // plus a dedicated non-blocking DMA copy stream so bg_stream_ compute overlaps with H2D/pack.
        err = cudaStreamCreateWithFlags(&bg_copy_stream_, cudaStreamNonBlocking);
        if (err != cudaSuccess) {
            destroy();
            return set_cuda_error(err, "cudaStreamCreateWithFlags(bg_copy_stream)");
        }
        non_uva_pack_tracker_ = new NonUvaPackTracker();
        non_uva_ring_idx_ = 0;

        prefill_tile_blocks_ = std::min<int32_t>(kPrefillTileBlocks, cfg_.max_blocks());
        const size_t max_tasks = static_cast<size_t>(H_kv * C);
        const size_t gather_kv_bytes = max_tasks * static_cast<size_t>(B * HK_DIM) * sizeof(int8_t);
        const size_t gather_sc_bytes = max_tasks * static_cast<size_t>(B) * sizeof(float);
        const size_t flush_kv_bytes = static_cast<size_t>(H_kv * B * HK_DIM) * sizeof(int8_t);
        const size_t flush_sc_bytes = static_cast<size_t>(H_kv * B) * sizeof(float);
        const size_t tile_kv_bytes = static_cast<size_t>(H_kv) * prefill_tile_blocks_ * static_cast<size_t>(B * HK_DIM) * sizeof(int8_t);
        const size_t tile_sc_bytes = static_cast<size_t>(H_kv) * prefill_tile_blocks_ * static_cast<size_t>(B) * sizeof(float);

        for (int32_t s = 0; s < kNonUvaRingSlots; ++s) {
            err = cudaEventCreateWithFlags(&stage_plan_ready_event_[s], cudaEventDisableTiming);
            if (err != cudaSuccess) {
                destroy();
                return set_cuda_error(err, "cudaEventCreate(stage_plan_ready_event)");
            }
            err = cudaEventCreateWithFlags(&stage_slot_done_event_[s], cudaEventDisableTiming);
            if (err != cudaSuccess) {
                destroy();
                return set_cuda_error(err, "cudaEventCreate(stage_slot_done_event)");
            }
            if (!alloc_gpu(reinterpret_cast<void**>(&stage_gather_k_i8_[s]), gather_kv_bytes, "cudaMalloc(stage_gather_k_i8)") ||
                !alloc_gpu(reinterpret_cast<void**>(&stage_gather_v_i8_[s]), gather_kv_bytes, "cudaMalloc(stage_gather_v_i8)") ||
                !alloc_gpu(reinterpret_cast<void**>(&stage_gather_k_scale_[s]), gather_sc_bytes, "cudaMalloc(stage_gather_k_scale)") ||
                !alloc_gpu(reinterpret_cast<void**>(&stage_gather_v_scale_[s]), gather_sc_bytes, "cudaMalloc(stage_gather_v_scale)") ||
                !alloc_gpu(reinterpret_cast<void**>(&stage_gather_h_[s]), max_tasks * sizeof(int32_t), "cudaMalloc(stage_gather_h)") ||
                !alloc_gpu(reinterpret_cast<void**>(&stage_gather_dst_slot_[s]), max_tasks * sizeof(int32_t), "cudaMalloc(stage_gather_dst_slot)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&stage_host_k_i8_[s]), gather_kv_bytes, "cudaHostAlloc(stage_host_k_i8)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&stage_host_v_i8_[s]), gather_kv_bytes, "cudaHostAlloc(stage_host_v_i8)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&stage_host_k_scale_[s]), gather_sc_bytes, "cudaHostAlloc(stage_host_k_scale)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&stage_host_v_scale_[s]), gather_sc_bytes, "cudaHostAlloc(stage_host_v_scale)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&stage_host_h_[s]), max_tasks * sizeof(int32_t), "cudaHostAlloc(stage_host_h)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&stage_host_dst_slot_[s]), max_tasks * sizeof(int32_t), "cudaHostAlloc(stage_host_dst_slot)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&stage_plan_host_src_[s]), max_tasks * sizeof(int32_t), "cudaHostAlloc(stage_plan_host_src)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&stage_plan_host_dst_[s]), max_tasks * sizeof(int32_t), "cudaHostAlloc(stage_plan_host_dst)") ||
                !alloc_pinned_default(reinterpret_cast<void**>(&stage_plan_host_valid_[s]), max_tasks * sizeof(uint8_t), "cudaHostAlloc(stage_plan_host_valid)")) {
                destroy();
                return OasisGgmlStatus::CUDA_ERROR;
            }
            // Zero-initialize pinned host staging so trailing unused slots copied by fixed-size async H2D are deterministic
            std::memset(stage_host_k_i8_[s], 0, gather_kv_bytes);
            std::memset(stage_host_v_i8_[s], 0, gather_kv_bytes);
            std::memset(stage_host_k_scale_[s], 0, gather_sc_bytes);
            std::memset(stage_host_v_scale_[s], 0, gather_sc_bytes);
            std::fill_n(stage_host_h_[s], max_tasks, -1);
            std::fill_n(stage_host_dst_slot_[s], max_tasks, -1);
        }

        if (!alloc_gpu(reinterpret_cast<void**>(&stage_flush_k_i8_), flush_kv_bytes, "cudaMalloc(stage_flush_k_i8)") ||
            !alloc_gpu(reinterpret_cast<void**>(&stage_flush_v_i8_), flush_kv_bytes, "cudaMalloc(stage_flush_v_i8)") ||
            !alloc_gpu(reinterpret_cast<void**>(&stage_flush_k_scale_), flush_sc_bytes, "cudaMalloc(stage_flush_k_scale)") ||
            !alloc_gpu(reinterpret_cast<void**>(&stage_flush_v_scale_), flush_sc_bytes, "cudaMalloc(stage_flush_v_scale)") ||
            !alloc_gpu(reinterpret_cast<void**>(&stage_tile_k_i8_), tile_kv_bytes, "cudaMalloc(stage_tile_k_i8)") ||
            !alloc_gpu(reinterpret_cast<void**>(&stage_tile_v_i8_), tile_kv_bytes, "cudaMalloc(stage_tile_v_i8)") ||
            !alloc_gpu(reinterpret_cast<void**>(&stage_tile_k_scale_), tile_sc_bytes, "cudaMalloc(stage_tile_k_scale)") ||
            !alloc_gpu(reinterpret_cast<void**>(&stage_tile_v_scale_), tile_sc_bytes, "cudaMalloc(stage_tile_v_scale)")) {
            destroy();
            return OasisGgmlStatus::CUDA_ERROR;
        }
    }

    // Step 2: Allocate GPU hot slabs, page tables, and sync events per layer.
    // Quest / SphereIndex indices are allocated only for KV-owning layers; shared layers alias their owner.
    for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
        auto& st = layers_[static_cast<size_t>(l)];
        st.retrieval_head_mask = cfg_.layer_retrieval_head_masks.empty()
            ? ~0ULL
            : cfg_.layer_retrieval_head_masks[static_cast<size_t>(l)];
        bool idx_ok = false;
        if (st.kv_source_layer != l) {
            const auto& src = layers_[static_cast<size_t>(st.kv_source_layer)];
            st.sphere_packed   = src.sphere_packed;
            st.sphere_scale    = src.sphere_scale;
            st.sphere_radii    = src.sphere_radii;
            st.idx_k_min       = src.idx_k_min;
            st.idx_k_max       = src.idx_k_max;
            st.idx_k_min_scale = src.idx_k_min_scale;
            st.idx_k_max_scale = src.idx_k_max_scale;
            st.tail_k_min      = src.tail_k_min;
            st.tail_k_max      = src.tail_k_max;
            idx_ok = true;
        } else if (is_sphere) {
            idx_ok =
                alloc_gpu(reinterpret_cast<void**>(&st.sphere_packed), sphere_packed_bytes, "cudaMalloc(sphere_packed)") &&
                alloc_gpu(reinterpret_cast<void**>(&st.sphere_scale), sphere_scale_bytes, "cudaMalloc(sphere_scale)") &&
                alloc_gpu(&st.sphere_radii, sphere_radii_bytes, "cudaMalloc(sphere_radii)");
        } else {
            idx_ok =
                alloc_gpu(reinterpret_cast<void**>(&st.idx_k_min), idx_kv_bytes, "cudaMalloc(idx_k_min)") &&
                alloc_gpu(reinterpret_cast<void**>(&st.idx_k_max), idx_kv_bytes, "cudaMalloc(idx_k_max)") &&
                alloc_gpu(reinterpret_cast<void**>(&st.idx_k_min_scale), idx_scale_bytes, "cudaMalloc(idx_k_min_scale)") &&
                alloc_gpu(reinterpret_cast<void**>(&st.idx_k_max_scale), idx_scale_bytes, "cudaMalloc(idx_k_max_scale)") &&
                alloc_gpu(reinterpret_cast<void**>(&st.tail_k_min), tail_bytes, "cudaMalloc(tail_k_min)") &&
                alloc_gpu(reinterpret_cast<void**>(&st.tail_k_max), tail_bytes, "cudaMalloc(tail_k_max)");
        }
        bool hot_ok = false;
        if (!owns_hot_slabs_) {
            const size_t idx = static_cast<size_t>(l);
            st.hot_k = cfg_.external_hot_k[idx];
            st.hot_v = cfg_.external_hot_v[idx];
            st.attn_mask_f16 = cfg_.enable_mask ? cfg_.external_attn_mask_f16[idx] : nullptr;
            st.hot_rel_pos = (cfg_.n_relative_extent > 0) ? cfg_.external_hot_rel_pos[idx] : nullptr;
            hot_ok = true;
        } else {
            hot_ok =
                alloc_gpu(&st.hot_k, hot_bytes, "cudaMalloc(hot_k)") &&
                alloc_gpu(&st.hot_v, hot_bytes, "cudaMalloc(hot_v)") &&
                (!cfg_.enable_mask || alloc_gpu(&st.attn_mask_f16, mask_bytes, "cudaMalloc(attn_mask_f16)")) &&
                (cfg_.n_relative_extent <= 0 || alloc_gpu(reinterpret_cast<void**>(&st.hot_rel_pos), rel_pos_bytes, "cudaMalloc(hot_rel_pos)"));
        }
        if (!hot_ok ||
            !idx_ok ||
            !alloc_gpu(reinterpret_cast<void**>(&st.d_seq_len), sizeof(int32_t), "cudaMalloc(d_seq_len)") ||
            !alloc_gpu(reinterpret_cast<void**>(&st.d_step), sizeof(int64_t), "cudaMalloc(d_step)") ||
            !alloc_gpu(reinterpret_cast<void**>(&st.gpu_to_cpu), static_cast<size_t>(H_kv * W) * sizeof(int32_t), "cudaMalloc(gpu_to_cpu)") ||
            !alloc_gpu(reinterpret_cast<void**>(&st.cpu_to_gpu), static_cast<size_t>(H_kv * M) * sizeof(int32_t), "cudaMalloc(cpu_to_gpu)") ||
            !alloc_gpu(reinterpret_cast<void**>(&st.last_selected_step), static_cast<size_t>(H_kv * W) * sizeof(int64_t), "cudaMalloc(lrs)") ||
            !alloc_gpu(reinterpret_cast<void**>(&st.src_cpu_blocks), static_cast<size_t>(H_kv * C) * sizeof(int32_t), "cudaMalloc(src_cpu_blocks)") ||
            !alloc_gpu(reinterpret_cast<void**>(&st.dst_gpu_slots), static_cast<size_t>(H_kv * C) * sizeof(int32_t), "cudaMalloc(dst_gpu_slots)") ||
            !alloc_gpu(reinterpret_cast<void**>(&st.admit_valid), static_cast<size_t>(H_kv * C) * sizeof(uint8_t), "cudaMalloc(admit_valid)") ||
            !alloc_gpu(reinterpret_cast<void**>(&st.topk_blocks), static_cast<size_t>(H_kv * S) * sizeof(int32_t), "cudaMalloc(topk_blocks)") ||
            !alloc_gpu(reinterpret_cast<void**>(&st.admitted_counter), sizeof(uint64_t), "cudaMalloc(admitted_counter)") ||
            !alloc_gpu(&st.q_staging, q_staging_bytes, "cudaMalloc(q_staging)")) {
            destroy();
            return OasisGgmlStatus::CUDA_ERROR;
        }

        err = cudaEventCreateWithFlags(&st.q_ready_event, cudaEventDisableTiming);
        if (err != cudaSuccess) {
            destroy();
            return set_cuda_error(err, "cudaEventCreate(q_ready_event)");
        }
        err = cudaEventCreateWithFlags(&st.ready_event, cudaEventDisableTiming);
        if (err != cudaSuccess) {
            destroy();
            return set_cuda_error(err, "cudaEventCreate(ready_event)");
        }
    }

    initialized_ = true;
    OasisGgmlStatus st = reset_all(nullptr);
    if (st != OasisGgmlStatus::OK) {
        destroy();
        return st;
    }
    err = cudaStreamSynchronize(nullptr);
    if (err != cudaSuccess) {
        destroy();
        return set_cuda_error(err, "cudaStreamSynchronize(init)");
    }
    return OasisGgmlStatus::OK;
}

void OasisGgmlPool::destroy() {
    if (!initialized_ && bg_stream_ == nullptr && bg_copy_stream_ == nullptr &&
        capture_join_event_ == nullptr && d_wht_signs_ == nullptr &&
        shared_scores_scratch_ == nullptr && prefill_scratch_k_ == nullptr &&
        prefill_scratch_v_ == nullptr && layers_.empty()) {
        return;
    }
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (bg_stream_ != nullptr) {
        (void) cudaStreamSynchronize(bg_stream_);
    }
    if (bg_copy_stream_ != nullptr) {
        (void) cudaStreamSynchronize(bg_copy_stream_);
    }
    if (prefill_scratch_k_) {
        (void) cudaFree(prefill_scratch_k_);
        prefill_scratch_k_ = nullptr;
    }
    if (prefill_scratch_v_) {
        (void) cudaFree(prefill_scratch_v_);
        prefill_scratch_v_ = nullptr;
    }
    prefill_scratch_cap_tokens_ = 0;
    for (int32_t l = 0; l < static_cast<int32_t>(layers_.size()); ++l) {
        auto& st = layers_[static_cast<size_t>(l)];
        const bool owns_backing = (st.kv_source_layer < 0 || st.kv_source_layer == l);
        if (st.q_ready_event) (void) cudaEventDestroy(st.q_ready_event);
        if (st.ready_event) (void) cudaEventDestroy(st.ready_event);
        if (owns_hot_slabs_) {
            if (st.hot_k) (void) cudaFree(st.hot_k);
            if (st.hot_v) (void) cudaFree(st.hot_v);
            if (st.attn_mask_f16) (void) cudaFree(st.attn_mask_f16);
            if (st.hot_rel_pos) (void) cudaFree(st.hot_rel_pos);
        }
        if (owns_backing) {
            if (st.host_k_i8) (void) cudaFreeHost(st.host_k_i8);
            if (st.host_v_i8) (void) cudaFreeHost(st.host_v_i8);
            if (st.host_k_scale) (void) cudaFreeHost(st.host_k_scale);
            if (st.host_v_scale) (void) cudaFreeHost(st.host_v_scale);
            if (st.idx_k_min) (void) cudaFree(st.idx_k_min);
            if (st.idx_k_max) (void) cudaFree(st.idx_k_max);
            if (st.idx_k_min_scale) (void) cudaFree(st.idx_k_min_scale);
            if (st.idx_k_max_scale) (void) cudaFree(st.idx_k_max_scale);
            if (st.tail_k_min) (void) cudaFree(st.tail_k_min);
            if (st.tail_k_max) (void) cudaFree(st.tail_k_max);
            if (st.sphere_packed) (void) cudaFree(st.sphere_packed);
            if (st.sphere_scale) (void) cudaFree(st.sphere_scale);
            if (st.sphere_radii) (void) cudaFree(st.sphere_radii);
        }
        if (st.d_seq_len) (void) cudaFree(st.d_seq_len);
        if (st.d_step) (void) cudaFree(st.d_step);
        if (st.gpu_to_cpu) (void) cudaFree(st.gpu_to_cpu);
        if (st.cpu_to_gpu) (void) cudaFree(st.cpu_to_gpu);
        if (st.last_selected_step) (void) cudaFree(st.last_selected_step);
        if (st.src_cpu_blocks) (void) cudaFree(st.src_cpu_blocks);
        if (st.dst_gpu_slots) (void) cudaFree(st.dst_gpu_slots);
        if (st.admit_valid) (void) cudaFree(st.admit_valid);
        if (st.topk_blocks) (void) cudaFree(st.topk_blocks);
        if (st.admitted_counter) (void) cudaFree(st.admitted_counter);
        if (st.q_staging) (void) cudaFree(st.q_staging);
    }
    layers_.clear();

    if (d_wht_signs_) {
        (void) cudaFree(d_wht_signs_);
        d_wht_signs_ = nullptr;
    }
    if (shared_scores_scratch_) {
        (void) cudaFree(shared_scores_scratch_);
        shared_scores_scratch_ = nullptr;
    }

    auto free_gpu_ptr = [](auto*& p) {
        if (p) { (void) cudaFree(p); p = nullptr; }
    };
    auto free_host_ptr = [](auto*& p) {
        if (p) { (void) cudaFreeHost(p); p = nullptr; }
    };
    for (int32_t s = 0; s < kNonUvaRingSlots; ++s) {
        free_gpu_ptr(stage_gather_k_i8_[s]);
        free_gpu_ptr(stage_gather_v_i8_[s]);
        free_gpu_ptr(stage_gather_k_scale_[s]);
        free_gpu_ptr(stage_gather_v_scale_[s]);
        free_gpu_ptr(stage_gather_h_[s]);
        free_gpu_ptr(stage_gather_dst_slot_[s]);
        free_host_ptr(stage_host_k_i8_[s]);
        free_host_ptr(stage_host_v_i8_[s]);
        free_host_ptr(stage_host_k_scale_[s]);
        free_host_ptr(stage_host_v_scale_[s]);
        free_host_ptr(stage_host_h_[s]);
        free_host_ptr(stage_host_dst_slot_[s]);
        free_host_ptr(stage_plan_host_src_[s]);
        free_host_ptr(stage_plan_host_dst_[s]);
        free_host_ptr(stage_plan_host_valid_[s]);
        if (stage_plan_ready_event_[s]) {
            (void) cudaEventDestroy(stage_plan_ready_event_[s]);
            stage_plan_ready_event_[s] = nullptr;
        }
        if (stage_slot_done_event_[s]) {
            (void) cudaEventDestroy(stage_slot_done_event_[s]);
            stage_slot_done_event_[s] = nullptr;
        }
    }
    non_uva_ring_idx_ = 0;
    free_gpu_ptr(stage_flush_k_i8_);
    free_gpu_ptr(stage_flush_v_i8_);
    free_gpu_ptr(stage_flush_k_scale_);
    free_gpu_ptr(stage_flush_v_scale_);
    free_gpu_ptr(stage_tile_k_i8_);
    free_gpu_ptr(stage_tile_v_i8_);
    free_gpu_ptr(stage_tile_k_scale_);
    free_gpu_ptr(stage_tile_v_scale_);
    prefill_tile_blocks_ = 0;
    use_uva_ = true;
    owns_hot_slabs_ = true;
    bg_capture_stream_.store(kNoCaptureStream, std::memory_order_release);

    if (capture_join_event_) {
        (void) cudaEventDestroy(capture_join_event_);
        capture_join_event_ = nullptr;
    }
    if (bg_copy_stream_) {
        (void) cudaStreamDestroy(bg_copy_stream_);
        bg_copy_stream_ = nullptr;
    }
    if (non_uva_pack_tracker_) {
        auto* tracker = static_cast<NonUvaPackTracker*>(non_uva_pack_tracker_);
        tracker->clear_after_sync();
        delete tracker;
        non_uva_pack_tracker_ = nullptr;
    }
    if (bg_stream_) {
        (void) cudaStreamDestroy(bg_stream_);
        bg_stream_ = nullptr;
    }
    initialized_ = false;
}

OasisGgmlStatus OasisGgmlPool::set_layer_retrieval_head_mask(int32_t layer, uint64_t mask) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (cfg_.n_head_kv > 64 && mask != ~0ULL) {
        last_error_ = "set_layer_retrieval_head_mask: mixed masks require n_head_kv <= 64";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (cfg_.n_relative_extent > 0) {
        const uint64_t all_bits = (cfg_.n_head_kv >= 64) ? ~0ULL : ((1ULL << cfg_.n_head_kv) - 1ULL);
        if ((mask & all_bits) != all_bits) {
            last_error_ = "set_layer_retrieval_head_mask: n_relative_extent > 0 requires all KV heads to remain retrieval heads";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    }
    if (!cfg_.has_per_head_mask()) {
        const uint64_t all_bits = (cfg_.n_head_kv >= 64) ? ~0ULL : ((1ULL << cfg_.n_head_kv) - 1ULL);
        const uint64_t masked = mask & all_bits;
        if (masked != all_bits && masked != 0ULL) {
            last_error_ = "set_layer_retrieval_head_mask: mixed masks require non-empty layer_retrieval_head_masks at init";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    }
    vs = sync_background();
    if (vs != OasisGgmlStatus::OK) return vs;
    vs = sync_layer_host_state_if_dirty(layer, nullptr);
    if (vs != OasisGgmlStatus::OK) return vs;
    auto& st = layers_[static_cast<size_t>(layer)];
    if (st.seq_len > 0) {
        last_error_ = "set_layer_retrieval_head_mask: layer already populated (call reset_layer first)";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (st.kv_source_layer != layer) {
        last_error_ = "set_layer_retrieval_head_mask: shared KV layer inherits its source layer's retrieval_head_mask";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    for (int32_t dl = layer + 1; dl < cfg_.n_full_layers; ++dl) {
        vs = sync_layer_host_state_if_dirty(dl, nullptr);
        if (vs != OasisGgmlStatus::OK) return vs;
        const auto& dep = layers_[static_cast<size_t>(dl)];
        if (dep.kv_source_layer == layer && dep.seq_len > 0) {
            last_error_ = "set_layer_retrieval_head_mask: dependent shared layer already populated (call reset_all first)";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    }
    st.retrieval_head_mask = mask;
    for (int32_t dl = layer + 1; dl < cfg_.n_full_layers; ++dl) {
        auto& dep = layers_[static_cast<size_t>(dl)];
        if (dep.kv_source_layer == layer) {
            dep.retrieval_head_mask = mask;
        }
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::sync_layer_host_state_if_dirty(int32_t layer, cudaStream_t stream) {
    auto& st = layers_[static_cast<size_t>(layer)];
    if (!st.device_state_dirty) return OasisGgmlStatus::OK;

    cudaError_t err = cudaStreamSynchronize(bg_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(sync_host_bg)");
    if (bg_copy_stream_ != nullptr) {
        err = cudaStreamSynchronize(bg_copy_stream_);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(sync_host_bg_copy)");
    }
    if (stream != nullptr) {
        err = cudaStreamSynchronize(stream);
    } else {
        err = cudaDeviceSynchronize();
    }
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(sync_host_main)");

    err = cudaMemcpy(&st.seq_len, st.d_seq_len, sizeof(int32_t), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy(d_seq_len -> host)");
    err = cudaMemcpy(&st.step, st.d_step, sizeof(int64_t), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy(d_step -> host)");
    st.flushed_blks = (st.seq_len > 0) ? ((st.seq_len - 1) / cfg_.block_size) : 0;
    st.device_state_dirty = false;
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::sync_host_state(cudaStream_t main_stream) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(sync_host_state)");
    for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
        OasisGgmlStatus vs = sync_layer_host_state_if_dirty(l, main_stream);
        if (vs != OasisGgmlStatus::OK) return vs;
    }
    return OasisGgmlStatus::OK;
}

bool OasisGgmlPool::has_pending_lookahead() const noexcept {
    for (const auto& st : layers_) {
        if (st.lookahead_pending) return true;
    }
    return false;
}

OasisGgmlStatus OasisGgmlPool::join_all_pending_to_stream(cudaStream_t main_stream) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (!has_pending_lookahead()) return OasisGgmlStatus::OK;

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(join_all_pending)");

    for (auto& st : layers_) {
        if (st.lookahead_pending) {
            cudaError_t err = cudaStreamWaitEvent(main_stream, st.ready_event, 0);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamWaitEvent(join_all_pending)");
            st.lookahead_pending = false;
        }
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::join_bg_in_capture(cudaStream_t main_stream) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    uintptr_t expected = reinterpret_cast<uintptr_t>(main_stream);
    if (!bg_capture_stream_.compare_exchange_strong(
            expected, kNoCaptureStream, std::memory_order_acq_rel, std::memory_order_acquire)) {
        return OasisGgmlStatus::OK;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(join_bg_in_capture)");

    cudaError_t err = cudaEventRecord(capture_join_event_, bg_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(capture_join_event)");
    err = cudaStreamWaitEvent(main_stream, capture_join_event_, 0);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamWaitEvent(capture_join_event)");
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::refresh_mask(int32_t layer, cudaStream_t stream) {
    auto& st = layers_[static_cast<size_t>(layer)];
    if (cfg_.enable_mask) {
        const int32_t mask_heads = cfg_.mask_head_count();
        build_hot_slab_mask_f16_kernel<<<static_cast<unsigned int>(mask_heads), 256, 0, stream>>>(
            st.gpu_to_cpu,
            reinterpret_cast<__half*>(st.attn_mask_f16),
            mask_heads,
            cfg_.n_head_q,
            cfg_.n_head_kv,
            cfg_.resident_blocks(),
            cfg_.block_size,
            cfg_.mask_n_q_pad,
            st.seq_len,
            nullptr
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "build_hot_slab_mask_f16_kernel");
    }
    if (cfg_.n_relative_extent > 0 && st.hot_rel_pos != nullptr) {
        build_hot_rel_pos_kernel<<<1, 256, 0, stream>>>(
            st.gpu_to_cpu,
            st.hot_rel_pos,
            cfg_.resident_blocks(),
            cfg_.block_size,
            cfg_.sink_blocks,
            cfg_.local_slot_start(),
            cfg_.n_relative_extent,
            st.seq_len,
            nullptr
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "build_hot_rel_pos_kernel");
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::refresh_mask_dynamic(int32_t layer, cudaStream_t stream) {
    auto& st = layers_[static_cast<size_t>(layer)];
    if (cfg_.enable_mask) {
        const int32_t mask_heads = cfg_.mask_head_count();
        build_hot_slab_mask_f16_kernel<<<static_cast<unsigned int>(mask_heads), 256, 0, stream>>>(
            st.gpu_to_cpu,
            reinterpret_cast<__half*>(st.attn_mask_f16),
            mask_heads,
            cfg_.n_head_q,
            cfg_.n_head_kv,
            cfg_.resident_blocks(),
            cfg_.block_size,
            cfg_.mask_n_q_pad,
            0,
            st.d_seq_len
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "build_hot_slab_mask_f16_kernel(dynamic)");
    }
    if (cfg_.n_relative_extent > 0 && st.hot_rel_pos != nullptr) {
        build_hot_rel_pos_kernel<<<1, 256, 0, stream>>>(
            st.gpu_to_cpu,
            st.hot_rel_pos,
            cfg_.resident_blocks(),
            cfg_.block_size,
            cfg_.sink_blocks,
            cfg_.local_slot_start(),
            cfg_.n_relative_extent,
            0,
            st.d_seq_len
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "build_hot_rel_pos_kernel(dynamic)");
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::reset_layer(int32_t layer, cudaStream_t main_stream) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(reset_layer)");

    // Ensure no background lookahead is in flight on this layer (or any dependent shared layer
    // reading this owner's aliased index/host backing) before zeroing.
    vs = wait_layer_ready(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    auto& st = layers_[static_cast<size_t>(layer)];
    if (st.kv_source_layer == layer) {
        for (int32_t dl = layer + 1; dl < cfg_.n_full_layers; ++dl) {
            if (layers_[static_cast<size_t>(dl)].kv_source_layer == layer) {
                vs = wait_layer_ready(dl, main_stream);
                if (vs != OasisGgmlStatus::OK) return vs;
            }
        }
    }
    const int64_t H_kv = cfg_.n_head_kv;
    const int64_t W = cfg_.resident_blocks();
    const int64_t M = cfg_.max_blocks();
    const int64_t C = std::max<int64_t>(kMaxTransferCap, cfg_.transfer_cap_c);

    cudaError_t err = cudaMemsetAsync(st.hot_k, 0, static_cast<size_t>(cfg_.hot_slab_bytes()), main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(hot_k)");
    err = cudaMemsetAsync(st.hot_v, 0, static_cast<size_t>(cfg_.hot_slab_bytes()), main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(hot_v)");
    err = cudaMemsetAsync(st.last_selected_step, 0, static_cast<size_t>(H_kv * W) * sizeof(int64_t), main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(lrs)");
    err = cudaMemsetAsync(st.admit_valid, 0, static_cast<size_t>(H_kv * C) * sizeof(uint8_t), main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(admit_valid)");
    err = cudaMemsetAsync(st.admitted_counter, 0, sizeof(uint64_t), main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(admitted_counter)");
    if (st.tail_k_min != nullptr && st.kv_source_layer == layer) {
        err = cudaMemsetAsync(st.tail_k_min, 0, static_cast<size_t>(H_kv * cfg_.head_dim) * sizeof(float), main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(tail_k_min)");
        err = cudaMemsetAsync(st.tail_k_max, 0, static_cast<size_t>(H_kv * cfg_.head_dim) * sizeof(float), main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(tail_k_max)");
    }
    err = cudaMemsetAsync(st.d_seq_len, 0, sizeof(int32_t), main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(d_seq_len)");
    err = cudaMemsetAsync(st.d_step, 0, sizeof(int64_t), main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(d_step)");

    launch_fill_i32(st.gpu_to_cpu, H_kv * W, -1, main_stream);
    launch_fill_i32(st.cpu_to_gpu, H_kv * M, -1, main_stream);
    launch_fill_i32(st.src_cpu_blocks, H_kv * C, -1, main_stream);
    launch_fill_i32(st.dst_gpu_slots, H_kv * C, -1, main_stream);

    err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "reset_layer(fill_i32)");

    st.seq_len = 0;
    st.flushed_blks = 0;
    st.step = 0;
    st.lookahead_pending = false;
    st.device_state_dirty = false;

    return refresh_mask(layer, main_stream);
}

OasisGgmlStatus OasisGgmlPool::reset_all(cudaStream_t main_stream) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(reset_all)");

    if (main_stream == nullptr) {
        // Ensure any in-flight non-blocking caller streams finish reading slabs/scratch before reset
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) return set_cuda_error(err, "cudaDeviceSynchronize(reset_all_pre)");
        release_prefill_scratch(nullptr);
    }

    for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
        OasisGgmlStatus st = reset_layer(l, main_stream);
        if (st != OasisGgmlStatus::OK) return st;
    }

    if (main_stream == nullptr) {
        // Ensure cleared slabs/tables/masks are visible to non-blocking caller streams (e.g. ggml-cuda)
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) return set_cuda_error(err, "cudaDeviceSynchronize(reset_all_post)");
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::truncate_layer(
    int32_t layer,
    int32_t new_seq_len,
    cudaStream_t main_stream
) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;

    if (new_seq_len <= 0) {
        return reset_layer(layer, main_stream);
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(truncate_layer)");

    // Ensure no background lookahead is in flight on this layer (or any dependent shared layer
    // reading this owner's aliased index/host backing) and sync device scalars if CUDA graphs ran.
    vs = wait_layer_ready(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;
    vs = sync_layer_host_state_if_dirty(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    auto& st = layers_[static_cast<size_t>(layer)];
    if (st.kv_source_layer == layer) {
        for (int32_t dl = layer + 1; dl < cfg_.n_full_layers; ++dl) {
            if (layers_[static_cast<size_t>(dl)].kv_source_layer == layer) {
                vs = wait_layer_ready(dl, main_stream);
                if (vs != OasisGgmlStatus::OK) return vs;
            }
        }
    }
    if (new_seq_len >= st.seq_len) {
        return OasisGgmlStatus::OK;
    }

    const int32_t H_kv = cfg_.n_head_kv;
    const int32_t W = cfg_.resident_blocks();
    const int32_t M = cfg_.max_blocks();
    const int32_t B = cfg_.block_size;
    const int32_t D = cfg_.head_dim;

    const int32_t old_open_blk = (st.seq_len - 1) / B;
    const int32_t final_n_blks = (new_seq_len + B - 1) / B;
    const int32_t new_last_blk = final_n_blks - 1;
    const int32_t new_n_full = new_seq_len / B;
    const int32_t open_valid = new_seq_len - new_last_blk * B;  // in [1, B]
    const int32_t open_slot = (new_last_blk < cfg_.sink_blocks) ? new_last_blk : cfg_.tail_slot();

    const bool owns_backing = (st.kv_source_layer == layer);
    OasisGgmlLayerState st_trunc = st;
    if (!owns_backing) {
        st_trunc.tail_k_min = nullptr;
        st_trunc.tail_k_max = nullptr;
    }

    // Zero stale GPU index entries for blocks >= new_n_full (up through old_open_blk) on owning layers only
    if (owns_backing && old_open_blk >= new_n_full) {
        const int32_t zero_blks = old_open_blk - new_n_full + 1;
        dim3 zgrid(static_cast<unsigned int>(zero_blks), static_cast<unsigned int>(H_kv));
        if (cfg_.index_mode == OasisIndexMode::SPHERE_INT4) {
            zero_sphere_index_range_kernel<<<zgrid, 256, 0, main_stream>>>(
                st.sphere_packed, st.sphere_scale, reinterpret_cast<__half*>(st.sphere_radii),
                H_kv, M, D, new_n_full, zero_blks
            );
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return set_cuda_error(err, "zero_sphere_index_range_kernel");
        } else {
            zero_quest_index_range_kernel<<<zgrid, 256, 0, main_stream>>>(
                st.idx_k_min, st.idx_k_max, st.idx_k_min_scale, st.idx_k_max_scale,
                H_kv, M, D, new_n_full, zero_blks
            );
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return set_cuda_error(err, "zero_quest_index_range_kernel");
        }
    }

    if (new_last_blk == old_open_blk) {
        // Case 1: Truncating within the SAME active open block (not yet flushed to host INT8).
        // Tokens [0 .. open_valid) are already in hot_k/hot_v at `open_slot` and all other resident
        // slots remain valid (< new_last_blk). Zero [open_valid .. B) and recompute tail extrema (Quest, owner only).
        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            dispatch_truncate_open_slot<__half>(cfg_, st_trunc, open_slot, open_valid, main_stream);
        } else {
            dispatch_truncate_open_slot<oasis_bf16>(cfg_, st_trunc, open_slot, open_valid, main_stream);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "truncate_open_slot_and_recompute_tail_kernel");

        st.seq_len = new_seq_len;
        st.flushed_blks = std::min(st.flushed_blks, new_n_full);
        set_i32_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_seq_len, new_seq_len);
        err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "set_i32_scalar_kernel(truncate_case1)");
        st.lookahead_pending = false;
        return refresh_mask(layer, main_stream);
    }

    // Case 2: new_last_blk < old_open_blk -> EVERY block in [0 .. new_last_blk] is guaranteed
    // already flushed to pinned host INT8 (`host_k_i8`/`host_v_i8`) and sealed in `idx_k_min/max`.
    // Re-seed hot-slab slots matching `append_prefill_chunk`'s exact OasisKV slot invariants:
    //   - Sink blocks [0 .. min(final_n_blks, sink_blocks)) -> slot b
    //   - Sparse slots -> most recent up to `sparse_blocks` blocks in [sink_blocks, ring_start_blk)
    //     (covers 100% of blocks when dense, i.e. final_n_blks <= W!)
    //   - Local ring -> [ring_start_blk, new_last_blk) -> lstart + (b - sink_blocks) % (local_blocks - 1)
    //   - Active open block `new_last_blk` (>= sink_blocks) -> tail_slot (W - 1)
    std::vector<int32_t> slot_to_blk_ret, slot_to_blk_loc;
    build_head_slot_maps(cfg_, final_n_blks, new_last_blk, slot_to_blk_ret, slot_to_blk_loc);

    // Snapshot previous per-head resident sparse blocks BEFORE clearing gpu_to_cpu so
    // suffix rollbacks (e.g., llama-server exact prefix reuse + 1-token re-eval) keep
    // already-retrieved sparse blocks hot in the GPU slab immediately on token 0!
    std::vector<int32_t> old_g2c(static_cast<size_t>(H_kv) * W, -1);
    cudaError_t err = cudaMemcpyAsync(
        old_g2c.data(), st.gpu_to_cpu, old_g2c.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(truncate_old_g2c)");
    err = cudaStreamSynchronize(main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(truncate_old_g2c)");

    const int32_t ring_cap = cfg_.local_blocks - 1;
    const int32_t ring_start_blk = std::max<int32_t>(cfg_.sink_blocks, new_last_blk - ring_cap);

    std::vector<int32_t> h_g2c(static_cast<size_t>(H_kv) * W, -1);
    for (int32_t h = 0; h < H_kv; ++h) {
        int32_t* dst_row = h_g2c.data() + static_cast<size_t>(h) * W;
        if (!is_retrieval_head(st.retrieval_head_mask, h)) {
            std::memcpy(dst_row, slot_to_blk_loc.data(), static_cast<size_t>(W) * sizeof(int32_t));
            continue;
        }
        std::memcpy(dst_row, slot_to_blk_ret.data(), static_cast<size_t>(W) * sizeof(int32_t));
        const int32_t elig_count = ring_start_blk - cfg_.sink_blocks;
        if (cfg_.sparse_blocks > 0 && elig_count > cfg_.sparse_blocks) {
            // Sparse regime: preserve valid previously retrieved blocks in [sink_blocks, ring_start_blk),
            // then fill remaining sparse slots with the most recent eligible blocks (preserving uniform occupancy).
            const int32_t s_begin = cfg_.sink_blocks;
            const int32_t s_end   = cfg_.local_slot_start();
            std::vector<int32_t> kept;
            kept.reserve(static_cast<size_t>(cfg_.sparse_blocks));
            const int32_t* prev_row = old_g2c.data() + static_cast<size_t>(h) * W;
            for (int32_t s = s_begin; s < s_end; ++s) {
                const int32_t b = prev_row[s];
                if (b >= cfg_.sink_blocks && b < ring_start_blk &&
                    std::find(kept.begin(), kept.end(), b) == kept.end()) {
                    kept.push_back(b);
                }
            }
            for (int32_t b = ring_start_blk - 1;
                 b >= cfg_.sink_blocks && static_cast<int32_t>(kept.size()) < cfg_.sparse_blocks;
                 --b) {
                if (std::find(kept.begin(), kept.end(), b) == kept.end()) {
                    kept.push_back(b);
                }
            }
            for (int32_t s = s_begin; s < s_end; ++s) {
                const int32_t ki = s - s_begin;
                dst_row[s] = (ki < static_cast<int32_t>(kept.size())) ? kept[static_cast<size_t>(ki)] : -1;
            }
        }
    }

    // Clear hot slab and rebuild gpu_to_cpu / cpu_to_gpu / last_selected_step
    err = cudaMemsetAsync(st.hot_k, 0, static_cast<size_t>(cfg_.hot_slab_bytes()), main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(truncate_hot_k)");
    err = cudaMemsetAsync(st.hot_v, 0, static_cast<size_t>(cfg_.hot_slab_bytes()), main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(truncate_hot_v)");
    err = cudaMemsetAsync(st.last_selected_step, 0, static_cast<size_t>(H_kv * W) * sizeof(int64_t), main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemsetAsync(truncate_lrs)");
    launch_fill_i32(st.cpu_to_gpu, static_cast<int64_t>(H_kv) * M, -1, main_stream);

    err = cudaMemcpyAsync(st.gpu_to_cpu, h_g2c.data(), h_g2c.size() * sizeof(int32_t), cudaMemcpyHostToDevice, main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(truncate_g2c)");
    // Ensure pageable h_g2c is consumed before leaving scope
    err = cudaStreamSynchronize(main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(truncate_g2c)");

    apply_reseeded_tables_kernel<<<static_cast<unsigned int>(H_kv), 256, 0, main_stream>>>(
        st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step, H_kv, W, M, st.step
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "apply_reseeded_tables_kernel");

    // Populate hot_k / hot_v for all occupied slots from pinned host KV (INT8 or WHT-INT4)
    if (use_uva_) {
        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            dispatch_reseed_uva<__half>(cfg_, st, d_wht_signs_, M, main_stream);
        } else {
            dispatch_reseed_uva<oasis_bf16>(cfg_, st, d_wht_signs_, M, main_stream);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "reseed_hot_slab_uva_kernel");
    } else {
        // Non-UVA fallback: double-buffered [2] stream of resident (h, slot, blk) pairs
        const int32_t max_batch = H_kv * std::max<int32_t>(kMaxTransferCap, cfg_.transfer_cap_c);
        const size_t blk_elems = static_cast<size_t>(B) * cfg_.host_kv_dim();
        const size_t blk_sc_elems = static_cast<size_t>(B);

        struct ReseedTask { int32_t h; int32_t slot; int32_t blk; };
        std::vector<ReseedTask> tasks;
        tasks.reserve(static_cast<size_t>(H_kv) * W);
        for (int32_t h = 0; h < H_kv; ++h) {
            const int32_t* row_map = h_g2c.data() + static_cast<size_t>(h) * W;
            for (int32_t s = 0; s < W; ++s) {
                int32_t b = row_map[s];
                if (b >= 0 && b < M) {
                    tasks.push_back({h, s, b});
                }
            }
        }

        // Wait for background streams before touching shared double-buffered staging ring
        err = cudaStreamSynchronize(bg_stream_);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(truncate_bg)");
        if (bg_copy_stream_ != nullptr) {
            err = cudaStreamSynchronize(bg_copy_stream_);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(truncate_bg_copy)");
        }

        int32_t batch_idx = 0;
        for (size_t off = 0; off < tasks.size(); off += static_cast<size_t>(max_batch), ++batch_idx) {
            const int32_t ring = batch_idx & 1;
            if (batch_idx >= kNonUvaRingSlots) {
                err = cudaEventSynchronize(stage_slot_done_event_[ring]);
                if (err != cudaSuccess) return set_cuda_error(err, "cudaEventSynchronize(truncate_ring)");
            }
            const int32_t cur_n = static_cast<int32_t>(std::min<size_t>(static_cast<size_t>(max_batch), tasks.size() - off));
            for (int32_t i = 0; i < cur_n; ++i) {
                const auto& tk = tasks[off + static_cast<size_t>(i)];
                const size_t src_blk_idx = static_cast<size_t>(tk.h) * M + static_cast<size_t>(tk.blk);
                const size_t dst_idx = static_cast<size_t>(i);
                std::memcpy(stage_host_k_i8_[ring] + dst_idx * blk_elems,
                            st.host_k_i8 + src_blk_idx * blk_elems, blk_elems * sizeof(int8_t));
                std::memcpy(stage_host_v_i8_[ring] + dst_idx * blk_elems,
                            st.host_v_i8 + src_blk_idx * blk_elems, blk_elems * sizeof(int8_t));
                std::memcpy(stage_host_k_scale_[ring] + dst_idx * blk_sc_elems,
                            st.host_k_scale + src_blk_idx * blk_sc_elems, blk_sc_elems * sizeof(float));
                std::memcpy(stage_host_v_scale_[ring] + dst_idx * blk_sc_elems,
                            st.host_v_scale + src_blk_idx * blk_sc_elems, blk_sc_elems * sizeof(float));
                stage_host_h_[ring][dst_idx] = tk.h;
                stage_host_dst_slot_[ring][dst_idx] = tk.slot;
            }
            const size_t n_v = static_cast<size_t>(cur_n);
            err = cudaMemcpyAsync(stage_gather_k_i8_[ring], stage_host_k_i8_[ring],
                                  n_v * blk_elems * sizeof(int8_t), cudaMemcpyHostToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(truncate_k_i8)");
            err = cudaMemcpyAsync(stage_gather_v_i8_[ring], stage_host_v_i8_[ring],
                                  n_v * blk_elems * sizeof(int8_t), cudaMemcpyHostToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(truncate_v_i8)");
            err = cudaMemcpyAsync(stage_gather_k_scale_[ring], stage_host_k_scale_[ring],
                                  n_v * blk_sc_elems * sizeof(float), cudaMemcpyHostToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(truncate_k_scale)");
            err = cudaMemcpyAsync(stage_gather_v_scale_[ring], stage_host_v_scale_[ring],
                                  n_v * blk_sc_elems * sizeof(float), cudaMemcpyHostToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(truncate_v_scale)");
            err = cudaMemcpyAsync(stage_gather_h_[ring], stage_host_h_[ring],
                                  n_v * sizeof(int32_t), cudaMemcpyHostToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(truncate_h)");
            err = cudaMemcpyAsync(stage_gather_dst_slot_[ring], stage_host_dst_slot_[ring],
                                  n_v * sizeof(int32_t), cudaMemcpyHostToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(truncate_dst_slot)");

            if (cfg_.kv_dtype == OasisGgmlDType::F16) {
                dispatch_staged_gather<__half>(
                    cfg_, st, d_wht_signs_,
                    stage_gather_k_i8_[ring], stage_gather_v_i8_[ring],
                    stage_gather_k_scale_[ring], stage_gather_v_scale_[ring],
                    stage_gather_h_[ring], stage_gather_dst_slot_[ring],
                    cur_n, main_stream);
            } else {
                dispatch_staged_gather<oasis_bf16>(
                    cfg_, st, d_wht_signs_,
                    stage_gather_k_i8_[ring], stage_gather_v_i8_[ring],
                    stage_gather_k_scale_[ring], stage_gather_v_scale_[ring],
                    stage_gather_h_[ring], stage_gather_dst_slot_[ring],
                    cur_n, main_stream);
            }
            err = cudaGetLastError();
            if (err != cudaSuccess) return set_cuda_error(err, "staged_gather_hot_slab_int8_kernel(truncate)");
            err = cudaEventRecord(stage_slot_done_event_[ring], main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(truncate_ring)");
        }
        if (batch_idx > 0) {
            err = cudaStreamSynchronize(main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(truncate_done)");
        }
    }

    // Zero tokens [open_valid .. B) in open_slot and recompute exact FP32 tail_k_min/tail_k_max (owner only)
    if (cfg_.kv_dtype == OasisGgmlDType::F16) {
        dispatch_truncate_open_slot<__half>(cfg_, st_trunc, open_slot, open_valid, main_stream);
    } else {
        dispatch_truncate_open_slot<oasis_bf16>(cfg_, st_trunc, open_slot, open_valid, main_stream);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "truncate_open_slot_and_recompute_tail_kernel");

    st.seq_len = new_seq_len;
    st.flushed_blks = new_n_full;
    set_i32_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_seq_len, new_seq_len);
    err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "set_i32_scalar_kernel(truncate_case2)");
    st.lookahead_pending = false;
    return refresh_mask(layer, main_stream);
}

OasisGgmlStatus OasisGgmlPool::truncate_all(int32_t new_seq_len, cudaStream_t main_stream) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (new_seq_len <= 0) {
        return reset_all(main_stream);
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(truncate_all)");

    if (main_stream == nullptr) {
        // Wait for any in-flight non-blocking caller streams & bg_stream before mutating slabs/scratch
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) return set_cuda_error(err, "cudaDeviceSynchronize(truncate_all_pre)");
        release_prefill_scratch(nullptr);
    }

    for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
        OasisGgmlStatus st = truncate_layer(l, new_seq_len, main_stream);
        if (st != OasisGgmlStatus::OK) return st;
    }

    if (main_stream == nullptr) {
        // Ensure truncated slabs/tables/masks are visible to non-blocking caller streams
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) return set_cuda_error(err, "cudaDeviceSynchronize(truncate_all_post)");
    }
    return OasisGgmlStatus::OK;
}

namespace {

struct Okvs1Header {
    char     magic[8];       // "OKVS1\0\0\0"
    uint32_t version;        // 2 (standard) or 3 (Shared-KV layer_kv_source table)
    int32_t  n_full_layers;
    int32_t  n_head_kv;
    int32_t  head_dim;
    int32_t  block_size;
    int32_t  index_mode;
    int32_t  host_quant;
    int32_t  kv_dtype;
    int32_t  seq_len;
    uint32_t payload_crc32;
    int64_t  step;
    uint64_t payload_bytes;
    uint64_t wht_seed;
    int32_t  rope_dim;
    int32_t  reserved;
};
static_assert(sizeof(Okvs1Header) == 80, "Okvs1Header must be exactly 80 bytes");

// Fast slice-by-8 IEEE 802.3 CRC32 (bit-identical to standard reflected CRC32, ~6-8x faster).
inline uint32_t okvs1_crc32(const uint8_t* data, size_t len) noexcept {
    static uint32_t tables[8][256];
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            tables[0][i] = c;
        }
        for (int t = 1; t < 8; ++t) {
            for (uint32_t i = 0; i < 256u; ++i) {
                const uint32_t prev = tables[t - 1][i];
                tables[t][i] = (prev >> 8) ^ tables[0][prev & 0xFFu];
            }
        }
    });
    uint32_t crc = 0xFFFFFFFFu;
    size_t i = 0;
#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    while (i + 8 <= len) {
        uint32_t lo = 0, hi = 0;
        std::memcpy(&lo, data + i, 4);
        std::memcpy(&hi, data + i + 4, 4);
        lo ^= crc;
        crc = tables[7][lo & 0xFFu] ^
              tables[6][(lo >> 8) & 0xFFu] ^
              tables[5][(lo >> 16) & 0xFFu] ^
              tables[4][(lo >> 24) & 0xFFu] ^
              tables[3][hi & 0xFFu] ^
              tables[2][(hi >> 8) & 0xFFu] ^
              tables[1][(hi >> 16) & 0xFFu] ^
              tables[0][(hi >> 24) & 0xFFu];
        i += 8;
    }
#endif
    while (i < len) {
        crc = tables[0][(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
        ++i;
    }
    return crc ^ 0xFFFFFFFFu;
}

inline bool okvs1_has_shared_layers(const OasisGgmlConfig& cfg) noexcept {
    return cfg.n_kv_owner_layers() < cfg.n_full_layers;
}

inline uint64_t okvs1_sharing_map_bytes(const OasisGgmlConfig& cfg) noexcept {
    return okvs1_has_shared_layers(cfg)
        ? (static_cast<uint64_t>(cfg.n_full_layers) * sizeof(int32_t))
        : 0u;
}

inline uint64_t okvs1_expected_payload_bytes(const OasisGgmlConfig& cfg, int32_t seq_len) noexcept {
    const uint64_t map_bytes = okvs1_sharing_map_bytes(cfg);
    if (seq_len <= 0) return map_bytes;
    const uint64_t L = static_cast<uint64_t>(cfg.n_kv_owner_layers());
    const uint64_t H_kv = static_cast<uint64_t>(cfg.n_head_kv);
    const uint64_t D = static_cast<uint64_t>(cfg.head_dim);
    const uint64_t B = static_cast<uint64_t>(cfg.block_size);
    const uint64_t HK_DIM = static_cast<uint64_t>(cfg.host_kv_dim());
    const uint64_t n_full = static_cast<uint64_t>(seq_len / cfg.block_size);
    const uint64_t rem = static_cast<uint64_t>(seq_len % cfg.block_size);
    const bool is_sphere = (cfg.index_mode == OasisIndexMode::SPHERE_INT4);

    uint64_t per_layer = 0u;
    if (n_full > 0u) {
        // Compressed host K, V + FP32 scales
        per_layer += 2u * H_kv * n_full * B * HK_DIM;
        per_layer += 2u * H_kv * n_full * B * sizeof(float);
        // Compressed GPU index for [0, n_full)
        if (is_sphere) {
            per_layer += H_kv * n_full * (D / 2u);
            per_layer += H_kv * n_full * sizeof(float);
            per_layer += H_kv * n_full * 2u * sizeof(uint16_t);
        } else {
            per_layer += 2u * H_kv * n_full * D;
            per_layer += 2u * H_kv * n_full * sizeof(float);
        }
    }
    if (!is_sphere) {
        // Exact FP32 tail_k_min, tail_k_max
        per_layer += 2u * H_kv * D * sizeof(float);
    }
    if (rem > 0u) {
        // Exact F16/BF16 open tail K, V ([H_kv, rem, D] * 2 bytes)
        per_layer += 2u * H_kv * rem * D * 2u;
    }
    return map_bytes + L * per_layer;
}

}  // namespace

OasisGgmlStatus OasisGgmlPool::export_state_size(
    size_t* out_size,
    cudaStream_t main_stream
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (out_size == nullptr) {
        last_error_ = "export_state_size: null out_size";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(export_state_size)");

    OasisGgmlStatus vs = sync_host_state(main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    const int32_t seq_len = layers_[0].seq_len;
    for (int32_t l = 1; l < cfg_.n_full_layers; ++l) {
        if (layers_[static_cast<size_t>(l)].seq_len != seq_len) {
            last_error_ = "export_state_size: layers have mismatched seq_len";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    }
    const uint64_t payload_bytes = okvs1_expected_payload_bytes(cfg_, seq_len);
    *out_size = sizeof(Okvs1Header) + static_cast<size_t>(payload_bytes);
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::export_state(
    std::vector<uint8_t>& out_bytes,
    cudaStream_t main_stream
) {
    size_t total_size = 0;
    OasisGgmlStatus vs = export_state_size(&total_size, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;
    out_bytes.resize(total_size);
    size_t written = 0;
    return export_state_into(out_bytes.data(), out_bytes.size(), &written, main_stream);
}

OasisGgmlStatus OasisGgmlPool::export_state_into(
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written,
    cudaStream_t main_stream
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (out_buf == nullptr) {
        last_error_ = "export_state_into: null out_buf";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(export_state)");

    // Ensure all async lookahead and stream work is complete and device scalars are synced
    OasisGgmlStatus vs = sync_background();
    if (vs != OasisGgmlStatus::OK) return vs;
    cudaError_t err = (main_stream != nullptr) ? cudaStreamSynchronize(main_stream) : cudaDeviceSynchronize();
    if (err != cudaSuccess) return set_cuda_error(err, "cudaSync(export_state_pre)");
    vs = sync_host_state(main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    const int32_t seq_len = layers_[0].seq_len;
    const int64_t step = layers_[0].step;
    for (int32_t l = 1; l < cfg_.n_full_layers; ++l) {
        if (layers_[static_cast<size_t>(l)].seq_len != seq_len) {
            last_error_ = "export_state: layers have mismatched seq_len";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    }

    const int32_t H_kv = cfg_.n_head_kv;
    const int32_t D = cfg_.head_dim;
    const int32_t B = cfg_.block_size;
    const int32_t M = cfg_.max_blocks();
    const int32_t HK_DIM = cfg_.host_kv_dim();
    const int32_t n_full = seq_len / B;
    const int32_t rem = seq_len % B;
    const bool is_sphere = (cfg_.index_mode == OasisIndexMode::SPHERE_INT4);

    // If seq_len > 0 and ends on an exact block boundary, ensure the completed active block
    // (which may not yet be flushed after single-token decode) is flushed & sealed idempotently
    // without mutating hot_k/hot_v, page tables, or tail extrema.
    if (seq_len > 0 && rem == 0) {
        const int32_t open_blk = n_full - 1;
        const int32_t open_slot = (open_blk < cfg_.sink_blocks) ? open_blk : cfg_.tail_slot();
        bool flushed_any = false;
        for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
            auto& st = layers_[static_cast<size_t>(l)];
            if (st.kv_source_layer != l) {
                st.flushed_blks = n_full;
                continue;
            }
            if (st.flushed_blks >= n_full) continue;
            flushed_any = true;
            int8_t* flush_k = use_uva_ ? st.dev_host_k_i8 : stage_flush_k_i8_;
            int8_t* flush_v = use_uva_ ? st.dev_host_v_i8 : stage_flush_v_i8_;
            float*  flush_ks = use_uva_ ? st.dev_host_k_scale : stage_flush_k_scale_;
            float*  flush_vs = use_uva_ ? st.dev_host_v_scale : stage_flush_v_scale_;
            const int32_t cpu_M = use_uva_ ? M : 1;
            const int32_t cpu_dst_blk = use_uva_ ? open_blk : 0;

            if (cfg_.kv_dtype == OasisGgmlDType::F16) {
                dispatch_flush_rotate<__half>(
                    cfg_, st, d_wht_signs_, flush_k, flush_v, flush_ks, flush_vs,
                    open_slot, open_blk, cpu_M, cpu_dst_blk, -1, -1, -1,
                    nullptr, nullptr, ~0ULL, main_stream);
            } else {
                dispatch_flush_rotate<oasis_bf16>(
                    cfg_, st, d_wht_signs_, flush_k, flush_v, flush_ks, flush_vs,
                    open_slot, open_blk, cpu_M, cpu_dst_blk, -1, -1, -1,
                    nullptr, nullptr, ~0ULL, main_stream);
            }
            err = cudaGetLastError();
            if (err != cudaSuccess) return set_cuda_error(err, "export_state(flush_boundary_block)");

            if (!use_uva_) {
                const size_t blk_kv_bytes = static_cast<size_t>(B) * HK_DIM;
                const size_t blk_sc_bytes = static_cast<size_t>(B) * sizeof(float);
                const size_t host_kv_pitch = static_cast<size_t>(M) * blk_kv_bytes;
                const size_t host_sc_pitch = static_cast<size_t>(M) * blk_sc_bytes;
                const size_t kv_off = static_cast<size_t>(open_blk) * blk_kv_bytes;
                const size_t sc_off = static_cast<size_t>(open_blk) * blk_sc_bytes;
                err = cudaMemcpy2DAsync(st.host_k_i8 + kv_off, host_kv_pitch, stage_flush_k_i8_, blk_kv_bytes,
                                        blk_kv_bytes, static_cast<size_t>(H_kv), cudaMemcpyDeviceToHost, main_stream);
                if (err != cudaSuccess) return set_cuda_error(err, "export_state(flush_k_i8)");
                err = cudaMemcpy2DAsync(st.host_v_i8 + kv_off, host_kv_pitch, stage_flush_v_i8_, blk_kv_bytes,
                                        blk_kv_bytes, static_cast<size_t>(H_kv), cudaMemcpyDeviceToHost, main_stream);
                if (err != cudaSuccess) return set_cuda_error(err, "export_state(flush_v_i8)");
                err = cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(st.host_k_scale) + sc_off, host_sc_pitch,
                                        stage_flush_k_scale_, blk_sc_bytes,
                                        blk_sc_bytes, static_cast<size_t>(H_kv), cudaMemcpyDeviceToHost, main_stream);
                if (err != cudaSuccess) return set_cuda_error(err, "export_state(flush_k_scale)");
                err = cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(st.host_v_scale) + sc_off, host_sc_pitch,
                                        stage_flush_v_scale_, blk_sc_bytes,
                                        blk_sc_bytes, static_cast<size_t>(H_kv), cudaMemcpyDeviceToHost, main_stream);
                if (err != cudaSuccess) return set_cuda_error(err, "export_state(flush_v_scale)");
            }
            st.flushed_blks = n_full;
        }
        if (flushed_any) {
            err = (main_stream != nullptr) ? cudaStreamSynchronize(main_stream) : cudaDeviceSynchronize();
            if (err != cudaSuccess) return set_cuda_error(err, "cudaSync(export_state_flush)");
        }
    }

    const uint64_t payload_bytes = okvs1_expected_payload_bytes(cfg_, seq_len);
    const size_t total_bytes = sizeof(Okvs1Header) + static_cast<size_t>(payload_bytes);
    if (out_cap < total_bytes) {
        last_error_ = "export_state_into: output buffer too small";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    uint8_t* ptr = out_buf + sizeof(Okvs1Header);
    const bool has_shared = okvs1_has_shared_layers(cfg_);
    if (has_shared) {
        for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
            const uint32_t src = static_cast<uint32_t>(cfg_.kv_source_layer(l));
            ptr[0] = static_cast<uint8_t>(src & 0xFFu);
            ptr[1] = static_cast<uint8_t>((src >> 8) & 0xFFu);
            ptr[2] = static_cast<uint8_t>((src >> 16) & 0xFFu);
            ptr[3] = static_cast<uint8_t>((src >> 24) & 0xFFu);
            ptr += 4;
        }
    }

    auto write_host_2d = [&](const void* src_base, size_t src_pitch, size_t row_bytes, size_t rows) {
        const uint8_t* src = reinterpret_cast<const uint8_t*>(src_base);
        for (size_t r = 0; r < rows; ++r) {
            std::memcpy(ptr, src + r * src_pitch, row_bytes);
            ptr += row_bytes;
        }
    };

    auto write_dev_2d = [&](const void* dev_base, size_t dev_pitch, size_t row_bytes, size_t rows, const char* tag) -> OasisGgmlStatus {
        cudaError_t e = cudaMemcpy2D(ptr, row_bytes, dev_base, dev_pitch, row_bytes, rows, cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) return set_cuda_error(e, tag);
        ptr += row_bytes * rows;
        return OasisGgmlStatus::OK;
    };

    std::vector<uint8_t> nhd_tmp;
    if (rem > 0 && cfg_.layout == OasisGgmlLayout::GGML_NHD) {
        nhd_tmp.resize(static_cast<size_t>(rem) * H_kv * D * 2u);
    }

    if (seq_len > 0) {
        const size_t blk_kv_bytes = static_cast<size_t>(B) * HK_DIM;
        const size_t blk_sc_bytes = static_cast<size_t>(B) * sizeof(float);
        const size_t host_kv_pitch = static_cast<size_t>(M) * blk_kv_bytes;
        const size_t host_sc_pitch = static_cast<size_t>(M) * blk_sc_bytes;
        const size_t full_kv_row = static_cast<size_t>(n_full) * blk_kv_bytes;
        const size_t full_sc_row = static_cast<size_t>(n_full) * blk_sc_bytes;
        const int32_t open_slot = (n_full < cfg_.sink_blocks) ? n_full : cfg_.tail_slot();

        for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
            const auto& st = layers_[static_cast<size_t>(l)];
            if (st.kv_source_layer != l) continue;

            if (n_full > 0) {
                write_host_2d(st.host_k_i8, host_kv_pitch, full_kv_row, static_cast<size_t>(H_kv));
                write_host_2d(st.host_v_i8, host_kv_pitch, full_kv_row, static_cast<size_t>(H_kv));
                write_host_2d(st.host_k_scale, host_sc_pitch, full_sc_row, static_cast<size_t>(H_kv));
                write_host_2d(st.host_v_scale, host_sc_pitch, full_sc_row, static_cast<size_t>(H_kv));

                if (is_sphere) {
                    const size_t d_half = static_cast<size_t>(D / 2);
                    vs = write_dev_2d(st.sphere_packed, static_cast<size_t>(M) * d_half,
                                      static_cast<size_t>(n_full) * d_half, static_cast<size_t>(H_kv), "export(sphere_packed)");
                    if (vs != OasisGgmlStatus::OK) return vs;
                    vs = write_dev_2d(st.sphere_scale, static_cast<size_t>(M) * sizeof(float),
                                      static_cast<size_t>(n_full) * sizeof(float), static_cast<size_t>(H_kv), "export(sphere_scale)");
                    if (vs != OasisGgmlStatus::OK) return vs;
                    vs = write_dev_2d(st.sphere_radii, static_cast<size_t>(M) * 2u * sizeof(uint16_t),
                                      static_cast<size_t>(n_full) * 2u * sizeof(uint16_t), static_cast<size_t>(H_kv), "export(sphere_radii)");
                    if (vs != OasisGgmlStatus::OK) return vs;
                } else {
                    const size_t d_bytes = static_cast<size_t>(D);
                    vs = write_dev_2d(st.idx_k_min, static_cast<size_t>(M) * d_bytes,
                                      static_cast<size_t>(n_full) * d_bytes, static_cast<size_t>(H_kv), "export(idx_k_min)");
                    if (vs != OasisGgmlStatus::OK) return vs;
                    vs = write_dev_2d(st.idx_k_max, static_cast<size_t>(M) * d_bytes,
                                      static_cast<size_t>(n_full) * d_bytes, static_cast<size_t>(H_kv), "export(idx_k_max)");
                    if (vs != OasisGgmlStatus::OK) return vs;
                    vs = write_dev_2d(st.idx_k_min_scale, static_cast<size_t>(M) * sizeof(float),
                                      static_cast<size_t>(n_full) * sizeof(float), static_cast<size_t>(H_kv), "export(idx_k_min_scale)");
                    if (vs != OasisGgmlStatus::OK) return vs;
                    vs = write_dev_2d(st.idx_k_max_scale, static_cast<size_t>(M) * sizeof(float),
                                      static_cast<size_t>(n_full) * sizeof(float), static_cast<size_t>(H_kv), "export(idx_k_max_scale)");
                    if (vs != OasisGgmlStatus::OK) return vs;
                }
            }

            if (!is_sphere) {
                const size_t tail_bytes = static_cast<size_t>(H_kv) * D * sizeof(float);
                err = cudaMemcpy(ptr, st.tail_k_min, tail_bytes, cudaMemcpyDeviceToHost);
                if (err != cudaSuccess) return set_cuda_error(err, "export(tail_k_min)");
                ptr += tail_bytes;
                err = cudaMemcpy(ptr, st.tail_k_max, tail_bytes, cudaMemcpyDeviceToHost);
                if (err != cudaSuccess) return set_cuda_error(err, "export(tail_k_max)");
                ptr += tail_bytes;
            }

            if (rem > 0) {
                const size_t tok_vec_bytes = static_cast<size_t>(D) * 2u;
                const size_t head_rem_bytes = static_cast<size_t>(rem) * tok_vec_bytes;
                const auto copy_open_tensor = [&](const void* hot_base, const char* tag) -> OasisGgmlStatus {
                    if (cfg_.layout == OasisGgmlLayout::GGML_HND) {
                        const uint8_t* src = reinterpret_cast<const uint8_t*>(hot_base) +
                                             static_cast<size_t>(open_slot) * cfg_.hot_slot_stride() * 2u;
                        return write_dev_2d(src, static_cast<size_t>(cfg_.hot_head_stride()) * 2u,
                                            head_rem_bytes, static_cast<size_t>(H_kv), tag);
                    } else {
                        const uint8_t* src = reinterpret_cast<const uint8_t*>(hot_base) +
                                             static_cast<size_t>(open_slot) * cfg_.hot_slot_stride() * 2u;
                        cudaError_t e = cudaMemcpy(nhd_tmp.data(), src, nhd_tmp.size(), cudaMemcpyDeviceToHost);
                        if (e != cudaSuccess) return set_cuda_error(e, tag);
                        for (int32_t h = 0; h < H_kv; ++h) {
                            for (int32_t t = 0; t < rem; ++t) {
                                const size_t src_off = (static_cast<size_t>(t) * H_kv + h) * tok_vec_bytes;
                                std::memcpy(ptr, nhd_tmp.data() + src_off, tok_vec_bytes);
                                ptr += tok_vec_bytes;
                            }
                        }
                        return OasisGgmlStatus::OK;
                    }
                };
                vs = copy_open_tensor(st.hot_k, "export(open_tail_k)");
                if (vs != OasisGgmlStatus::OK) return vs;
                vs = copy_open_tensor(st.hot_v, "export(open_tail_v)");
                if (vs != OasisGgmlStatus::OK) return vs;
            }
        }
    }

    Okvs1Header hdr{};
    std::memcpy(hdr.magic, "OKVS1\0\0\0", 8);
    hdr.version = has_shared ? 3u : 2u;
    hdr.n_full_layers = cfg_.n_full_layers;
    hdr.n_head_kv = cfg_.n_head_kv;
    hdr.head_dim = cfg_.head_dim;
    hdr.block_size = cfg_.block_size;
    hdr.index_mode = static_cast<int32_t>(cfg_.index_mode);
    hdr.host_quant = static_cast<int32_t>(cfg_.host_quant);
    hdr.kv_dtype = static_cast<int32_t>(cfg_.kv_dtype);
    hdr.seq_len = seq_len;
    hdr.step = step;
    hdr.payload_bytes = payload_bytes;
    hdr.wht_seed = cfg_.wht_seed;
    hdr.rope_dim = cfg_.rope_dim;
    hdr.reserved = 0;
    hdr.payload_crc32 = okvs1_crc32(out_buf + sizeof(Okvs1Header), static_cast<size_t>(payload_bytes));
    std::memcpy(out_buf, &hdr, sizeof(Okvs1Header));
    if (out_written != nullptr) {
        *out_written = total_bytes;
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::import_state(
    const uint8_t* data,
    size_t size,
    cudaStream_t main_stream
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (data == nullptr || size < sizeof(Okvs1Header)) {
        last_error_ = "import_state: buffer too small for OKVS1 header";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    Okvs1Header hdr{};
    std::memcpy(&hdr, data, sizeof(Okvs1Header));
    if (std::memcmp(hdr.magic, "OKVS1\0\0\0", 8) != 0) {
        last_error_ = "import_state: invalid OKVS1 magic";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const bool has_shared = okvs1_has_shared_layers(cfg_);
    const uint32_t expected_version = has_shared ? 3u : 2u;
    if (hdr.version != expected_version) {
        last_error_ = "import_state: unsupported or mismatched OKVS1 version";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (hdr.n_full_layers != cfg_.n_full_layers ||
        hdr.n_head_kv != cfg_.n_head_kv ||
        hdr.head_dim != cfg_.head_dim ||
        hdr.block_size != cfg_.block_size ||
        hdr.index_mode != static_cast<int32_t>(cfg_.index_mode) ||
        hdr.host_quant != static_cast<int32_t>(cfg_.host_quant) ||
        hdr.kv_dtype != static_cast<int32_t>(cfg_.kv_dtype) ||
        hdr.wht_seed != cfg_.wht_seed ||
        hdr.rope_dim != cfg_.rope_dim ||
        hdr.reserved != 0) {
        last_error_ = "import_state: geometry, WHT seed, rope_dim, or quantization signature mismatch";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (hdr.seq_len < 0 || hdr.seq_len > cfg_.max_seq_len || hdr.step < 0) {
        last_error_ = "import_state: seq_len or step out of range";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }
    const uint64_t avail_payload = static_cast<uint64_t>(size - sizeof(Okvs1Header));
    const uint64_t expected_payload = okvs1_expected_payload_bytes(cfg_, hdr.seq_len);
    if (hdr.payload_bytes != avail_payload || hdr.payload_bytes != expected_payload) {
        last_error_ = "import_state: payload size mismatch";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const uint8_t* payload = data + sizeof(Okvs1Header);
    const uint32_t got_crc = okvs1_crc32(payload, static_cast<size_t>(hdr.payload_bytes));
    if (got_crc != hdr.payload_crc32) {
        last_error_ = "import_state: CRC32 mismatch (corrupted OKVS1 payload)";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const uint64_t map_bytes = okvs1_sharing_map_bytes(cfg_);
    if (has_shared) {
        for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
            const size_t off = static_cast<size_t>(l) * 4u;
            const uint32_t got_src =
                static_cast<uint32_t>(payload[off + 0u]) |
                (static_cast<uint32_t>(payload[off + 1u]) << 8) |
                (static_cast<uint32_t>(payload[off + 2u]) << 16) |
                (static_cast<uint32_t>(payload[off + 3u]) << 24);
            if (got_src != static_cast<uint32_t>(cfg_.kv_source_layer(l))) {
                last_error_ = "import_state: shared-KV layer map mismatch";
                return OasisGgmlStatus::INVALID_ARGUMENT;
            }
        }
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(import_state)");

    OasisGgmlStatus vs = sync_background();
    if (vs != OasisGgmlStatus::OK) return vs;
    vs = reset_all(main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    if (hdr.seq_len == 0) {
        for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
            auto& st = layers_[static_cast<size_t>(l)];
            st.step = hdr.step;
            set_i64_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_step, hdr.step);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return set_cuda_error(err, "set_i64_scalar_kernel(import_empty)");
        }
        cudaError_t err = (main_stream != nullptr)
            ? cudaStreamSynchronize(main_stream)
            : cudaDeviceSynchronize();
        if (err != cudaSuccess) return set_cuda_error(err, "cudaSync(import_empty)");
        return OasisGgmlStatus::OK;
    }

    const int32_t H_kv = cfg_.n_head_kv;
    const int32_t D = cfg_.head_dim;
    const int32_t B = cfg_.block_size;
    const int32_t W = cfg_.resident_blocks();
    const int32_t M = cfg_.max_blocks();
    const int32_t HK_DIM = cfg_.host_kv_dim();
    const int32_t seq_len = hdr.seq_len;
    const int32_t n_full = seq_len / B;
    const int32_t rem = seq_len % B;
    const bool is_sphere = (cfg_.index_mode == OasisIndexMode::SPHERE_INT4);

    // Compute OasisKV hot-slab slot assignments per head group matching truncate_layer / append_prefill_chunk invariants
    const int32_t final_n_blks = (seq_len + B - 1) / B;
    const int32_t new_last_blk = final_n_blks - 1;
    std::vector<int32_t> slot_to_blk_ret, slot_to_blk_loc;
    build_head_slot_maps(cfg_, final_n_blks, new_last_blk, slot_to_blk_ret, slot_to_blk_loc);

    struct ReseedTask { int32_t h; int32_t slot; int32_t blk; };
    std::vector<std::vector<int32_t>> h_g2c_per_layer(static_cast<size_t>(cfg_.n_full_layers));
    std::vector<std::vector<ReseedTask>> non_uva_tasks_per_layer(static_cast<size_t>(cfg_.n_full_layers));
    for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
        const uint64_t rmask = layers_[static_cast<size_t>(l)].retrieval_head_mask;
        auto& h_g2c_l = h_g2c_per_layer[static_cast<size_t>(l)];
        h_g2c_l.resize(static_cast<size_t>(H_kv) * W);
        for (int32_t h = 0; h < H_kv; ++h) {
            const auto& row_map = is_retrieval_head(rmask, h) ? slot_to_blk_ret : slot_to_blk_loc;
            std::memcpy(h_g2c_l.data() + static_cast<size_t>(h) * W,
                        row_map.data(), static_cast<size_t>(W) * sizeof(int32_t));
        }
        if (!use_uva_) {
            auto& tasks_l = non_uva_tasks_per_layer[static_cast<size_t>(l)];
            tasks_l.reserve(static_cast<size_t>(H_kv) * W);
            for (int32_t h = 0; h < H_kv; ++h) {
                const auto& row_map = is_retrieval_head(rmask, h) ? slot_to_blk_ret : slot_to_blk_loc;
                for (int32_t s = 0; s < W; ++s) {
                    int32_t b = row_map[static_cast<size_t>(s)];
                    if (b >= 0 && b < n_full) {
                        tasks_l.push_back({h, s, b});
                    }
                }
            }
        }
    }

    const uint8_t* ptr = payload + map_bytes;
    auto read_host_2d = [&](void* dst_base, size_t dst_pitch, size_t row_bytes, size_t rows) {
        uint8_t* dst = reinterpret_cast<uint8_t*>(dst_base);
        for (size_t r = 0; r < rows; ++r) {
            std::memcpy(dst + r * dst_pitch, ptr, row_bytes);
            ptr += row_bytes;
        }
    };
    auto read_dev_2d = [&](void* dev_base, size_t dev_pitch, size_t row_bytes, size_t rows, const char* tag) -> OasisGgmlStatus {
        cudaError_t e = cudaMemcpy2DAsync(dev_base, dev_pitch, ptr, row_bytes, row_bytes, rows, cudaMemcpyHostToDevice, main_stream);
        if (e != cudaSuccess) return set_cuda_error(e, tag);
        ptr += row_bytes * rows;
        return OasisGgmlStatus::OK;
    };

    const size_t blk_kv_bytes = static_cast<size_t>(B) * HK_DIM;
    const size_t blk_sc_bytes = static_cast<size_t>(B) * sizeof(float);
    const size_t host_kv_pitch = static_cast<size_t>(M) * blk_kv_bytes;
    const size_t host_sc_pitch = static_cast<size_t>(M) * blk_sc_bytes;
    const size_t full_kv_row = static_cast<size_t>(n_full) * blk_kv_bytes;
    const size_t full_sc_row = static_cast<size_t>(n_full) * blk_sc_bytes;
    const int32_t open_slot = (n_full < cfg_.sink_blocks) ? n_full : cfg_.tail_slot();
    const int32_t max_batch = H_kv * std::max<int32_t>(kMaxTransferCap, cfg_.transfer_cap_c);

    std::vector<uint8_t> nhd_tmp;
    if (rem > 0 && cfg_.layout == OasisGgmlLayout::GGML_NHD) {
        nhd_tmp.resize(static_cast<size_t>(rem) * H_kv * D * 2u);
    }

    for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
        auto& st = layers_[static_cast<size_t>(l)];

        if (st.kv_source_layer != l) {
            // Shared-KV tail layer: owner `src` (< l) was already imported & synchronized above.
            // Mirror owner's hot slab & page tables directly (zero duplicate payload bytes).
            const auto& src = layers_[static_cast<size_t>(st.kv_source_layer)];
            cudaError_t err = cudaMemcpyAsync(st.hot_k, src.hot_k, static_cast<size_t>(cfg_.hot_slab_bytes()),
                                              cudaMemcpyDeviceToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "import_shared(hot_k)");
            err = cudaMemcpyAsync(st.hot_v, src.hot_v, static_cast<size_t>(cfg_.hot_slab_bytes()),
                                  cudaMemcpyDeviceToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "import_shared(hot_v)");
            err = cudaMemcpyAsync(st.gpu_to_cpu, src.gpu_to_cpu, static_cast<size_t>(H_kv * W) * sizeof(int32_t),
                                  cudaMemcpyDeviceToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "import_shared(gpu_to_cpu)");
            err = cudaMemcpyAsync(st.cpu_to_gpu, src.cpu_to_gpu, static_cast<size_t>(H_kv * M) * sizeof(int32_t),
                                  cudaMemcpyDeviceToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "import_shared(cpu_to_gpu)");
            err = cudaMemcpyAsync(st.last_selected_step, src.last_selected_step,
                                  static_cast<size_t>(H_kv * W) * sizeof(int64_t),
                                  cudaMemcpyDeviceToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "import_shared(lrs)");

            st.seq_len = hdr.seq_len;
            st.flushed_blks = n_full;
            st.step = hdr.step;
            st.lookahead_pending = false;
            st.device_state_dirty = false;
            set_i32_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_seq_len, hdr.seq_len);
            set_i64_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_step, hdr.step);
            err = cudaGetLastError();
            if (err != cudaSuccess) return set_cuda_error(err, "set_scalar_kernels(import_shared)");

            vs = refresh_mask(l, main_stream);
            if (vs != OasisGgmlStatus::OK) return vs;

            err = cudaStreamSynchronize(main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(import_shared)");
            continue;
        }

        if (n_full > 0) {
            read_host_2d(st.host_k_i8, host_kv_pitch, full_kv_row, static_cast<size_t>(H_kv));
            read_host_2d(st.host_v_i8, host_kv_pitch, full_kv_row, static_cast<size_t>(H_kv));
            read_host_2d(st.host_k_scale, host_sc_pitch, full_sc_row, static_cast<size_t>(H_kv));
            read_host_2d(st.host_v_scale, host_sc_pitch, full_sc_row, static_cast<size_t>(H_kv));

            if (is_sphere) {
                const size_t d_half = static_cast<size_t>(D / 2);
                vs = read_dev_2d(st.sphere_packed, static_cast<size_t>(M) * d_half,
                                 static_cast<size_t>(n_full) * d_half, static_cast<size_t>(H_kv), "import(sphere_packed)");
                if (vs != OasisGgmlStatus::OK) return vs;
                vs = read_dev_2d(st.sphere_scale, static_cast<size_t>(M) * sizeof(float),
                                 static_cast<size_t>(n_full) * sizeof(float), static_cast<size_t>(H_kv), "import(sphere_scale)");
                if (vs != OasisGgmlStatus::OK) return vs;
                vs = read_dev_2d(st.sphere_radii, static_cast<size_t>(M) * 2u * sizeof(uint16_t),
                                 static_cast<size_t>(n_full) * 2u * sizeof(uint16_t), static_cast<size_t>(H_kv), "import(sphere_radii)");
                if (vs != OasisGgmlStatus::OK) return vs;
            } else {
                const size_t d_bytes = static_cast<size_t>(D);
                vs = read_dev_2d(st.idx_k_min, static_cast<size_t>(M) * d_bytes,
                                 static_cast<size_t>(n_full) * d_bytes, static_cast<size_t>(H_kv), "import(idx_k_min)");
                if (vs != OasisGgmlStatus::OK) return vs;
                vs = read_dev_2d(st.idx_k_max, static_cast<size_t>(M) * d_bytes,
                                 static_cast<size_t>(n_full) * d_bytes, static_cast<size_t>(H_kv), "import(idx_k_max)");
                if (vs != OasisGgmlStatus::OK) return vs;
                vs = read_dev_2d(st.idx_k_min_scale, static_cast<size_t>(M) * sizeof(float),
                                 static_cast<size_t>(n_full) * sizeof(float), static_cast<size_t>(H_kv), "import(idx_k_min_scale)");
                if (vs != OasisGgmlStatus::OK) return vs;
                vs = read_dev_2d(st.idx_k_max_scale, static_cast<size_t>(M) * sizeof(float),
                                 static_cast<size_t>(n_full) * sizeof(float), static_cast<size_t>(H_kv), "import(idx_k_max_scale)");
                if (vs != OasisGgmlStatus::OK) return vs;
            }
        }

        if (!is_sphere) {
            const size_t tail_bytes = static_cast<size_t>(H_kv) * D * sizeof(float);
            cudaError_t e = cudaMemcpyAsync(st.tail_k_min, ptr, tail_bytes, cudaMemcpyHostToDevice, main_stream);
            if (e != cudaSuccess) return set_cuda_error(e, "import(tail_k_min)");
            ptr += tail_bytes;
            e = cudaMemcpyAsync(st.tail_k_max, ptr, tail_bytes, cudaMemcpyHostToDevice, main_stream);
            if (e != cudaSuccess) return set_cuda_error(e, "import(tail_k_max)");
            ptr += tail_bytes;
        }

        // Upload per-layer gpu_to_cpu (respecting 2-group retrieval_head_mask) and rebuild cpu_to_gpu + lrs
        const auto& h_g2c = h_g2c_per_layer[static_cast<size_t>(l)];
        const auto& non_uva_tasks = non_uva_tasks_per_layer[static_cast<size_t>(l)];
        cudaError_t err = cudaMemcpyAsync(st.gpu_to_cpu, h_g2c.data(), h_g2c.size() * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "import(g2c)");
        apply_reseeded_tables_kernel<<<static_cast<unsigned int>(H_kv), 256, 0, main_stream>>>(
            st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step, H_kv, W, M, hdr.step
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "apply_reseeded_tables_kernel(import)");

        // Re-seed hot slab slots whose block < n_full from compressed host KV
        if (n_full > 0) {
            if (use_uva_) {
                if (cfg_.kv_dtype == OasisGgmlDType::F16) {
                    dispatch_reseed_uva<__half>(cfg_, st, d_wht_signs_, n_full, main_stream);
                } else {
                    dispatch_reseed_uva<oasis_bf16>(cfg_, st, d_wht_signs_, n_full, main_stream);
                }
                err = cudaGetLastError();
                if (err != cudaSuccess) return set_cuda_error(err, "reseed_hot_slab_uva_kernel(import)");
            } else {
                const size_t blk_elems = static_cast<size_t>(B) * HK_DIM;
                const size_t blk_sc_elems = static_cast<size_t>(B);
                int32_t batch_idx = 0;
                for (size_t off = 0; off < non_uva_tasks.size(); off += static_cast<size_t>(max_batch), ++batch_idx) {
                    const int32_t ring = batch_idx & 1;
                    if (batch_idx >= kNonUvaRingSlots) {
                        err = cudaEventSynchronize(stage_slot_done_event_[ring]);
                        if (err != cudaSuccess) return set_cuda_error(err, "cudaEventSynchronize(import_ring)");
                    }
                    const int32_t cur_n = static_cast<int32_t>(
                        std::min<size_t>(static_cast<size_t>(max_batch), non_uva_tasks.size() - off));
                    for (int32_t i = 0; i < cur_n; ++i) {
                        const auto& tk = non_uva_tasks[off + static_cast<size_t>(i)];
                        const size_t src_blk_idx = static_cast<size_t>(tk.h) * M + static_cast<size_t>(tk.blk);
                        const size_t dst_idx = static_cast<size_t>(i);
                        std::memcpy(stage_host_k_i8_[ring] + dst_idx * blk_elems,
                                    st.host_k_i8 + src_blk_idx * blk_elems, blk_elems);
                        std::memcpy(stage_host_v_i8_[ring] + dst_idx * blk_elems,
                                    st.host_v_i8 + src_blk_idx * blk_elems, blk_elems);
                        std::memcpy(stage_host_k_scale_[ring] + dst_idx * blk_sc_elems,
                                    st.host_k_scale + src_blk_idx * blk_sc_elems, blk_sc_elems * sizeof(float));
                        std::memcpy(stage_host_v_scale_[ring] + dst_idx * blk_sc_elems,
                                    st.host_v_scale + src_blk_idx * blk_sc_elems, blk_sc_elems * sizeof(float));
                        stage_host_h_[ring][dst_idx] = tk.h;
                        stage_host_dst_slot_[ring][dst_idx] = tk.slot;
                    }
                    const size_t n_v = static_cast<size_t>(cur_n);
                    err = cudaMemcpyAsync(stage_gather_k_i8_[ring], stage_host_k_i8_[ring], n_v * blk_elems, cudaMemcpyHostToDevice, main_stream);
                    if (err != cudaSuccess) return set_cuda_error(err, "import(stage_k)");
                    err = cudaMemcpyAsync(stage_gather_v_i8_[ring], stage_host_v_i8_[ring], n_v * blk_elems, cudaMemcpyHostToDevice, main_stream);
                    if (err != cudaSuccess) return set_cuda_error(err, "import(stage_v)");
                    err = cudaMemcpyAsync(stage_gather_k_scale_[ring], stage_host_k_scale_[ring], n_v * blk_sc_elems * sizeof(float), cudaMemcpyHostToDevice, main_stream);
                    if (err != cudaSuccess) return set_cuda_error(err, "import(stage_ks)");
                    err = cudaMemcpyAsync(stage_gather_v_scale_[ring], stage_host_v_scale_[ring], n_v * blk_sc_elems * sizeof(float), cudaMemcpyHostToDevice, main_stream);
                    if (err != cudaSuccess) return set_cuda_error(err, "import(stage_vs)");
                    err = cudaMemcpyAsync(stage_gather_h_[ring], stage_host_h_[ring], n_v * sizeof(int32_t), cudaMemcpyHostToDevice, main_stream);
                    if (err != cudaSuccess) return set_cuda_error(err, "import(stage_h)");
                    err = cudaMemcpyAsync(stage_gather_dst_slot_[ring], stage_host_dst_slot_[ring], n_v * sizeof(int32_t), cudaMemcpyHostToDevice, main_stream);
                    if (err != cudaSuccess) return set_cuda_error(err, "import(stage_slot)");
                    if (cfg_.kv_dtype == OasisGgmlDType::F16) {
                        dispatch_staged_gather<__half>(
                            cfg_, st, d_wht_signs_,
                            stage_gather_k_i8_[ring], stage_gather_v_i8_[ring],
                            stage_gather_k_scale_[ring], stage_gather_v_scale_[ring],
                            stage_gather_h_[ring], stage_gather_dst_slot_[ring],
                            cur_n, main_stream);
                    } else {
                        dispatch_staged_gather<oasis_bf16>(
                            cfg_, st, d_wht_signs_,
                            stage_gather_k_i8_[ring], stage_gather_v_i8_[ring],
                            stage_gather_k_scale_[ring], stage_gather_v_scale_[ring],
                            stage_gather_h_[ring], stage_gather_dst_slot_[ring],
                            cur_n, main_stream);
                    }
                    err = cudaGetLastError();
                    if (err != cudaSuccess) return set_cuda_error(err, "staged_gather_kernel(import)");
                    err = cudaEventRecord(stage_slot_done_event_[ring], main_stream);
                    if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(import_ring)");
                }
                if (batch_idx > 0) {
                    err = cudaStreamSynchronize(main_stream);
                    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(import_done)");
                }
            }
        }

        // Upload exact F16/BF16 open tail block [0, rem) into open_slot
        if (rem > 0) {
            const size_t tok_vec_bytes = static_cast<size_t>(D) * 2u;
            const size_t head_rem_bytes = static_cast<size_t>(rem) * tok_vec_bytes;
            const auto upload_open_tensor = [&](void* hot_base, const char* tag) -> OasisGgmlStatus {
                if (cfg_.layout == OasisGgmlLayout::GGML_HND) {
                    uint8_t* dst = reinterpret_cast<uint8_t*>(hot_base) +
                                   static_cast<size_t>(open_slot) * cfg_.hot_slot_stride() * 2u;
                    return read_dev_2d(dst, static_cast<size_t>(cfg_.hot_head_stride()) * 2u,
                                       head_rem_bytes, static_cast<size_t>(H_kv), tag);
                } else {
                    for (int32_t h = 0; h < H_kv; ++h) {
                        for (int32_t t = 0; t < rem; ++t) {
                            const size_t dst_off = (static_cast<size_t>(t) * H_kv + h) * tok_vec_bytes;
                            std::memcpy(nhd_tmp.data() + dst_off, ptr, tok_vec_bytes);
                            ptr += tok_vec_bytes;
                        }
                    }
                    uint8_t* dst = reinterpret_cast<uint8_t*>(hot_base) +
                                   static_cast<size_t>(open_slot) * cfg_.hot_slot_stride() * 2u;
                    cudaError_t e = cudaMemcpyAsync(dst, nhd_tmp.data(), nhd_tmp.size(), cudaMemcpyHostToDevice, main_stream);
                    if (e != cudaSuccess) return set_cuda_error(e, tag);
                    e = cudaStreamSynchronize(main_stream);
                    if (e != cudaSuccess) return set_cuda_error(e, "cudaStreamSynchronize(import_nhd_tail)");
                    return OasisGgmlStatus::OK;
                }
            };
            vs = upload_open_tensor(st.hot_k, "import(open_tail_k)");
            if (vs != OasisGgmlStatus::OK) return vs;
            vs = upload_open_tensor(st.hot_v, "import(open_tail_v)");
            if (vs != OasisGgmlStatus::OK) return vs;
        }

        st.seq_len = hdr.seq_len;
        st.flushed_blks = n_full;
        st.step = hdr.step;
        st.lookahead_pending = false;
        st.device_state_dirty = false;
        set_i32_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_seq_len, hdr.seq_len);
        set_i64_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_step, hdr.step);
        err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "set_scalar_kernels(import)");

        vs = refresh_mask(l, main_stream);
        if (vs != OasisGgmlStatus::OK) return vs;

        // Sync before advancing to next layer / exiting scope (data & h_g2c are pageable host buffers)
        err = cudaStreamSynchronize(main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(import_layer)");
    }

    if (main_stream == nullptr) {
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) return set_cuda_error(err, "cudaDeviceSynchronize(import_post)");
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::begin_new_block(
    int32_t layer,
    int32_t new_blk,
    cudaStream_t main_stream
) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (new_blk < 0 || new_blk >= cfg_.max_blocks()) {
        last_error_ = "begin_new_block: new_blk out of range";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(begin_new_block)");

    // Ensure no background lookahead is in flight on this layer before mutating hot_k/v & page tables
    vs = wait_layer_ready(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    auto& st = layers_[static_cast<size_t>(layer)];
    const int32_t sink = cfg_.sink_blocks;
    const int32_t lstart = cfg_.local_slot_start();
    const int32_t tail_slot = cfg_.tail_slot();

    int32_t prev_blk = new_blk - 1;
    int32_t prev_slot = -1;
    int32_t ring_slot = -1;
    int32_t new_slot = (new_blk < sink) ? new_blk : tail_slot;

    if (prev_blk >= 0) {
        if (prev_blk < sink) {
            prev_slot = prev_blk;
            ring_slot = -1;  // Sink blocks stay permanently pinned in their sink slot
        } else {
            prev_slot = tail_slot;
            if (cfg_.local_blocks > 1) {
                int32_t ring_cap = cfg_.local_blocks - 1;
                ring_slot = lstart + ((prev_blk - sink) % ring_cap);
            } else {
                ring_slot = -1;
            }
        }
    }

    if (st.kv_source_layer != layer) {
        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            rotate_zero_rebind_shared_kernel<__half><<<static_cast<unsigned int>(cfg_.n_head_kv), 256, 0, main_stream>>>(
                reinterpret_cast<__half*>(st.hot_k),
                reinterpret_cast<__half*>(st.hot_v),
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                cfg_.n_head_kv, cfg_.resident_blocks(), cfg_.max_blocks(), cfg_.block_size, cfg_.head_dim,
                cfg_.max_seq_len, cfg_.sink_blocks, cfg_.local_blocks, cfg_.local_slot_start(),
                cfg_.hot_head_stride(), cfg_.hot_slot_stride(), cfg_.hot_tok_stride(),
                prev_slot, prev_blk, ring_slot, new_slot, new_blk, st.step,
                nullptr, nullptr, st.retrieval_head_mask, cfg_.effective_local_only_blocks());
        } else {
            rotate_zero_rebind_shared_kernel<oasis_bf16><<<static_cast<unsigned int>(cfg_.n_head_kv), 256, 0, main_stream>>>(
                reinterpret_cast<oasis_bf16*>(st.hot_k),
                reinterpret_cast<oasis_bf16*>(st.hot_v),
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                cfg_.n_head_kv, cfg_.resident_blocks(), cfg_.max_blocks(), cfg_.block_size, cfg_.head_dim,
                cfg_.max_seq_len, cfg_.sink_blocks, cfg_.local_blocks, cfg_.local_slot_start(),
                cfg_.hot_head_stride(), cfg_.hot_slot_stride(), cfg_.hot_tok_stride(),
                prev_slot, prev_blk, ring_slot, new_slot, new_blk, st.step,
                nullptr, nullptr, st.retrieval_head_mask, cfg_.effective_local_only_blocks());
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "rotate_zero_rebind_shared_kernel");
        if (prev_blk >= 0) {
            st.flushed_blks = std::max(st.flushed_blks, prev_blk + 1);
        }
        return OasisGgmlStatus::OK;
    }

    int8_t* flush_k = use_uva_ ? st.dev_host_k_i8 : stage_flush_k_i8_;
    int8_t* flush_v = use_uva_ ? st.dev_host_v_i8 : stage_flush_v_i8_;
    float*  flush_ks = use_uva_ ? st.dev_host_k_scale : stage_flush_k_scale_;
    float*  flush_vs = use_uva_ ? st.dev_host_v_scale : stage_flush_v_scale_;
    const int32_t cpu_M = use_uva_ ? cfg_.max_blocks() : 1;
    const int32_t cpu_dst_blk = use_uva_ ? prev_blk : 0;

    if (cfg_.kv_dtype == OasisGgmlDType::F16) {
        dispatch_flush_rotate<__half>(
            cfg_, st, d_wht_signs_, flush_k, flush_v, flush_ks, flush_vs,
            prev_slot, prev_blk, cpu_M, cpu_dst_blk, ring_slot, new_slot, new_blk,
            nullptr, nullptr, st.retrieval_head_mask, main_stream);
    } else {
        dispatch_flush_rotate<oasis_bf16>(
            cfg_, st, d_wht_signs_, flush_k, flush_v, flush_ks, flush_vs,
            prev_slot, prev_blk, cpu_M, cpu_dst_blk, ring_slot, new_slot, new_blk,
            nullptr, nullptr, st.retrieval_head_mask, main_stream);
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "flush_rotate_zero_seal_rebind_kernel");

    if (!use_uva_ && prev_slot >= 0 && prev_blk >= 0 && prev_blk < cfg_.max_blocks()) {
        const size_t blk_kv_bytes = static_cast<size_t>(cfg_.block_size) * cfg_.host_kv_dim() * sizeof(int8_t);
        const size_t blk_sc_bytes = static_cast<size_t>(cfg_.block_size) * sizeof(float);
        const size_t host_kv_pitch = static_cast<size_t>(cfg_.max_blocks()) * blk_kv_bytes;
        const size_t host_sc_pitch = static_cast<size_t>(cfg_.max_blocks()) * blk_sc_bytes;
        const size_t kv_off = static_cast<size_t>(prev_blk) * blk_kv_bytes;
        const size_t sc_off = static_cast<size_t>(prev_blk) * blk_sc_bytes;
        const size_t H_kv = static_cast<size_t>(cfg_.n_head_kv);

        // Flush ALL KV heads to pinned host backing so truncate, continuation prefill, and OKVS1 stay lossless.
        err = cudaMemcpy2DAsync(st.host_k_i8 + kv_off, host_kv_pitch, stage_flush_k_i8_, blk_kv_bytes,
                                blk_kv_bytes, H_kv, cudaMemcpyDeviceToHost, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy2DAsync(flush_k_i8)");
        err = cudaMemcpy2DAsync(st.host_v_i8 + kv_off, host_kv_pitch, stage_flush_v_i8_, blk_kv_bytes,
                                blk_kv_bytes, H_kv, cudaMemcpyDeviceToHost, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy2DAsync(flush_v_i8)");
        err = cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(st.host_k_scale) + sc_off, host_sc_pitch,
                                stage_flush_k_scale_, blk_sc_bytes,
                                blk_sc_bytes, H_kv, cudaMemcpyDeviceToHost, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy2DAsync(flush_k_scale)");
        err = cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(st.host_v_scale) + sc_off, host_sc_pitch,
                                stage_flush_v_scale_, blk_sc_bytes,
                                blk_sc_bytes, H_kv, cudaMemcpyDeviceToHost, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy2DAsync(flush_v_scale)");
    }
    if (prev_blk >= 0) {
        st.flushed_blks = std::max(st.flushed_blks, prev_blk + 1);
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::append_decode_token_impl(
    int32_t layer,
    const void* k_new_dev,
    const void* v_new_dev,
    OasisGgmlDType input_dtype,
    int32_t pos,
    cudaStream_t main_stream
) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;
    const bool is_shared = cfg_.is_shared_layer(layer);
    if (is_shared) {
        if (k_new_dev != nullptr || v_new_dev != nullptr) {
            last_error_ = "append_decode_token: shared layer expects null k_new_dev and v_new_dev";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    } else if (k_new_dev == nullptr || v_new_dev == nullptr) {
        last_error_ = "append_decode_token: null k_new_dev or v_new_dev";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(append_decode_token)");

    // Ensure any background lookahead has landed & sync device scalars if CUDA graphs ran previously
    vs = wait_layer_ready(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;
    vs = sync_layer_host_state_if_dirty(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    auto& st = layers_[static_cast<size_t>(layer)];
    if (pos != st.seq_len || pos < 0 || pos >= cfg_.max_seq_len) {
        last_error_ = "append_decode_token: pos must equal current seq_len and be < max_seq_len";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }

    if (is_shared) {
        const int32_t src_l = st.kv_source_layer;
        vs = sync_layer_host_state_if_dirty(src_l, main_stream);
        if (vs != OasisGgmlStatus::OK) return vs;
        const auto& src = layers_[static_cast<size_t>(src_l)];
        if (src.seq_len != pos + 1) {
            last_error_ = "append_decode_token: shared layer source must append token before shared layer";
            return OasisGgmlStatus::OUT_OF_RANGE;
        }
    }

    const int32_t B = cfg_.block_size;
    const int32_t blk = pos / B;
    const int32_t off = pos - blk * B;

    if (pos > 0 && off == 0) {
        vs = begin_new_block(layer, blk, main_stream);
        if (vs != OasisGgmlStatus::OK) return vs;
    }

    const int32_t dst_slot = (blk < cfg_.sink_blocks) ? blk : cfg_.tail_slot();
    const int64_t total = static_cast<int64_t>(cfg_.n_head_kv) * cfg_.head_dim;
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);

    if (is_shared) {
        const auto& src = layers_[static_cast<size_t>(st.kv_source_layer)];
        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            append_decode_token_shared_kernel<__half><<<blocks, threads, 0, main_stream>>>(
                reinterpret_cast<__half*>(st.hot_k),
                reinterpret_cast<__half*>(st.hot_v),
                reinterpret_cast<const __half*>(src.hot_k),
                reinterpret_cast<const __half*>(src.hot_v),
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                cfg_.n_head_kv, cfg_.resident_blocks(), cfg_.max_blocks(), cfg_.head_dim,
                cfg_.hot_head_stride(), cfg_.hot_slot_stride(), cfg_.hot_tok_stride(),
                blk, off, dst_slot, st.step);
        } else {
            append_decode_token_shared_kernel<oasis_bf16><<<blocks, threads, 0, main_stream>>>(
                reinterpret_cast<oasis_bf16*>(st.hot_k),
                reinterpret_cast<oasis_bf16*>(st.hot_v),
                reinterpret_cast<const oasis_bf16*>(src.hot_k),
                reinterpret_cast<const oasis_bf16*>(src.hot_v),
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                cfg_.n_head_kv, cfg_.resident_blocks(), cfg_.max_blocks(), cfg_.head_dim,
                cfg_.hot_head_stride(), cfg_.hot_slot_stride(), cfg_.hot_tok_stride(),
                blk, off, dst_slot, st.step);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "append_decode_token_shared_kernel");

        st.seq_len = pos + 1;
        set_i32_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_seq_len, st.seq_len);
        err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "set_i32_scalar_kernel(append_decode_shared)");
        return refresh_mask(layer, main_stream);
    }

    if (cfg_.kv_dtype == OasisGgmlDType::F16) {
        if (input_dtype == OasisGgmlDType::F32) {
            dispatch_append_decode<__half, float>(cfg_, st, k_new_dev, v_new_dev, blk, off, dst_slot, blocks, threads, main_stream);
        } else if (input_dtype == OasisGgmlDType::F16) {
            dispatch_append_decode<__half, __half>(cfg_, st, k_new_dev, v_new_dev, blk, off, dst_slot, blocks, threads, main_stream);
        } else {
            dispatch_append_decode<__half, oasis_bf16>(cfg_, st, k_new_dev, v_new_dev, blk, off, dst_slot, blocks, threads, main_stream);
        }
    } else {
        if (input_dtype == OasisGgmlDType::F32) {
            dispatch_append_decode<oasis_bf16, float>(cfg_, st, k_new_dev, v_new_dev, blk, off, dst_slot, blocks, threads, main_stream);
        } else if (input_dtype == OasisGgmlDType::BF16) {
            dispatch_append_decode<oasis_bf16, oasis_bf16>(cfg_, st, k_new_dev, v_new_dev, blk, off, dst_slot, blocks, threads, main_stream);
        } else {
            dispatch_append_decode<oasis_bf16, __half>(cfg_, st, k_new_dev, v_new_dev, blk, off, dst_slot, blocks, threads, main_stream);
        }
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "append_decode_token_kernel");

    st.seq_len = pos + 1;
    set_i32_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_seq_len, st.seq_len);
    err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "set_i32_scalar_kernel(append_decode)");
    return refresh_mask(layer, main_stream);
}

OasisGgmlStatus OasisGgmlPool::append_decode_token_graph_impl(
    int32_t layer,
    const void* k_new_dev,
    const void* v_new_dev,
    OasisGgmlDType input_dtype,
    cudaStream_t main_stream
) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (!use_uva_) {
        last_error_ = "append_decode_token_graph: CUDA graph decode requires UVA (use_uva_ == true)";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const bool is_shared = cfg_.is_shared_layer(layer);
    if (is_shared) {
        if (k_new_dev != nullptr || v_new_dev != nullptr) {
            last_error_ = "append_decode_token_graph: shared layer expects null k_new_dev and v_new_dev";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    } else if (k_new_dev == nullptr || v_new_dev == nullptr) {
        last_error_ = "append_decode_token_graph: null k_new_dev or v_new_dev";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(append_decode_graph)");

    auto& st = layers_[static_cast<size_t>(layer)];

    if (is_shared) {
        const auto& src = layers_[static_cast<size_t>(st.kv_source_layer)];
        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            rotate_zero_rebind_shared_kernel<__half><<<static_cast<unsigned int>(cfg_.n_head_kv), 256, 0, main_stream>>>(
                reinterpret_cast<__half*>(st.hot_k),
                reinterpret_cast<__half*>(st.hot_v),
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                cfg_.n_head_kv, cfg_.resident_blocks(), cfg_.max_blocks(), cfg_.block_size, cfg_.head_dim,
                cfg_.max_seq_len, cfg_.sink_blocks, cfg_.local_blocks, cfg_.local_slot_start(),
                cfg_.hot_head_stride(), cfg_.hot_slot_stride(), cfg_.hot_tok_stride(),
                -1, -1, -1, -1, -1, 0,
                st.d_seq_len, st.d_step, st.retrieval_head_mask, cfg_.effective_local_only_blocks());
        } else {
            rotate_zero_rebind_shared_kernel<oasis_bf16><<<static_cast<unsigned int>(cfg_.n_head_kv), 256, 0, main_stream>>>(
                reinterpret_cast<oasis_bf16*>(st.hot_k),
                reinterpret_cast<oasis_bf16*>(st.hot_v),
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                cfg_.n_head_kv, cfg_.resident_blocks(), cfg_.max_blocks(), cfg_.block_size, cfg_.head_dim,
                cfg_.max_seq_len, cfg_.sink_blocks, cfg_.local_blocks, cfg_.local_slot_start(),
                cfg_.hot_head_stride(), cfg_.hot_slot_stride(), cfg_.hot_tok_stride(),
                -1, -1, -1, -1, -1, 0,
                st.d_seq_len, st.d_step, st.retrieval_head_mask, cfg_.effective_local_only_blocks());
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "rotate_zero_rebind_shared_kernel(graph)");

        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            append_decode_token_shared_dynamic_kernel<__half><<<1, 256, 0, main_stream>>>(
                reinterpret_cast<__half*>(st.hot_k),
                reinterpret_cast<__half*>(st.hot_v),
                reinterpret_cast<const __half*>(src.hot_k),
                reinterpret_cast<const __half*>(src.hot_v),
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                st.d_seq_len, st.d_step,
                cfg_.n_head_kv, cfg_.resident_blocks(), cfg_.max_blocks(), cfg_.block_size, cfg_.head_dim,
                cfg_.max_seq_len, cfg_.sink_blocks,
                cfg_.hot_head_stride(), cfg_.hot_slot_stride(), cfg_.hot_tok_stride());
        } else {
            append_decode_token_shared_dynamic_kernel<oasis_bf16><<<1, 256, 0, main_stream>>>(
                reinterpret_cast<oasis_bf16*>(st.hot_k),
                reinterpret_cast<oasis_bf16*>(st.hot_v),
                reinterpret_cast<const oasis_bf16*>(src.hot_k),
                reinterpret_cast<const oasis_bf16*>(src.hot_v),
                st.gpu_to_cpu, st.cpu_to_gpu, st.last_selected_step,
                st.d_seq_len, st.d_step,
                cfg_.n_head_kv, cfg_.resident_blocks(), cfg_.max_blocks(), cfg_.block_size, cfg_.head_dim,
                cfg_.max_seq_len, cfg_.sink_blocks,
                cfg_.hot_head_stride(), cfg_.hot_slot_stride(), cfg_.hot_tok_stride());
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "append_decode_token_shared_dynamic_kernel");

        st.device_state_dirty = true;
        return refresh_mask_dynamic(layer, main_stream);
    }

    // 1) Fixed-topology boundary flush + ring rotate + index seal + zero + rebind
    //    (early-exits on device in ~10 ns whenever *d_seq_len == 0 or *d_seq_len % B != 0)
    if (cfg_.kv_dtype == OasisGgmlDType::F16) {
        dispatch_flush_rotate<__half>(
            cfg_, st, d_wht_signs_,
            st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale,
            -1, -1, cfg_.max_blocks(), -1, -1, -1, -1,
            st.d_seq_len, st.d_step, st.retrieval_head_mask, main_stream);
    } else {
        dispatch_flush_rotate<oasis_bf16>(
            cfg_, st, d_wht_signs_,
            st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale,
            -1, -1, cfg_.max_blocks(), -1, -1, -1, -1,
            st.d_seq_len, st.d_step, st.retrieval_head_mask, main_stream);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "dispatch_flush_rotate(graph)");

    // 2) Single-CTA dynamic append + *d_seq_len = pos + 1
    if (cfg_.kv_dtype == OasisGgmlDType::F16) {
        if (input_dtype == OasisGgmlDType::F32) {
            dispatch_append_decode_dynamic<__half, float>(cfg_, st, k_new_dev, v_new_dev, main_stream);
        } else if (input_dtype == OasisGgmlDType::F16) {
            dispatch_append_decode_dynamic<__half, __half>(cfg_, st, k_new_dev, v_new_dev, main_stream);
        } else {
            dispatch_append_decode_dynamic<__half, oasis_bf16>(cfg_, st, k_new_dev, v_new_dev, main_stream);
        }
    } else {
        if (input_dtype == OasisGgmlDType::F32) {
            dispatch_append_decode_dynamic<oasis_bf16, float>(cfg_, st, k_new_dev, v_new_dev, main_stream);
        } else if (input_dtype == OasisGgmlDType::BF16) {
            dispatch_append_decode_dynamic<oasis_bf16, oasis_bf16>(cfg_, st, k_new_dev, v_new_dev, main_stream);
        } else {
            dispatch_append_decode_dynamic<oasis_bf16, __half>(cfg_, st, k_new_dev, v_new_dev, main_stream);
        }
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "append_decode_token_dynamic_kernel");

    st.device_state_dirty = true;
    return refresh_mask_dynamic(layer, main_stream);
}

OasisGgmlStatus OasisGgmlPool::append_decode_token_graph(
    int32_t layer,
    const void* k_new_dev,
    const void* v_new_dev,
    cudaStream_t main_stream
) {
    return append_decode_token_graph_impl(layer, k_new_dev, v_new_dev, cfg_.kv_dtype, main_stream);
}

OasisGgmlStatus OasisGgmlPool::append_decode_token_graph_f32(
    int32_t layer,
    const float* k_new_dev,
    const float* v_new_dev,
    cudaStream_t main_stream
) {
    return append_decode_token_graph_impl(layer, k_new_dev, v_new_dev, OasisGgmlDType::F32, main_stream);
}

OasisGgmlStatus OasisGgmlPool::append_decode_token(
    int32_t layer,
    const void* k_new_dev,
    const void* v_new_dev,
    int32_t pos,
    cudaStream_t main_stream
) {
    return append_decode_token_impl(layer, k_new_dev, v_new_dev, cfg_.kv_dtype, pos, main_stream);
}

OasisGgmlStatus OasisGgmlPool::append_decode_token_f32(
    int32_t layer,
    const float* k_new_dev,
    const float* v_new_dev,
    int32_t pos,
    cudaStream_t main_stream
) {
    return append_decode_token_impl(layer, k_new_dev, v_new_dev, OasisGgmlDType::F32, pos, main_stream);
}

OasisGgmlStatus OasisGgmlPool::prefill_layer(
    int32_t layer,
    const void* k_dev,
    const void* v_dev,
    int32_t prompt_len,
    OasisGgmlLayout input_layout,
    cudaStream_t main_stream
) {
    OasisGgmlStatus vs = reset_layer(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (prompt_len == 0) return OasisGgmlStatus::OK;
    return append_prefill_chunk_impl(layer, k_dev, v_dev, cfg_.kv_dtype, 0, prompt_len, input_layout, main_stream);
}

OasisGgmlStatus OasisGgmlPool::prefill_layer_f32(
    int32_t layer,
    const float* k_dev,
    const float* v_dev,
    int32_t prompt_len,
    OasisGgmlLayout input_layout,
    cudaStream_t main_stream
) {
    OasisGgmlStatus vs = reset_layer(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (prompt_len == 0) return OasisGgmlStatus::OK;
    return append_prefill_chunk_impl(layer, k_dev, v_dev, OasisGgmlDType::F32, 0, prompt_len, input_layout, main_stream);
}

OasisGgmlStatus OasisGgmlPool::append_prefill_chunk(
    int32_t layer,
    const void* k_dev,
    const void* v_dev,
    int32_t start_pos,
    int32_t n_tokens,
    OasisGgmlLayout input_layout,
    cudaStream_t main_stream
) {
    return append_prefill_chunk_impl(layer, k_dev, v_dev, cfg_.kv_dtype, start_pos, n_tokens, input_layout, main_stream);
}

OasisGgmlStatus OasisGgmlPool::append_prefill_chunk_f32(
    int32_t layer,
    const float* k_dev,
    const float* v_dev,
    int32_t start_pos,
    int32_t n_tokens,
    OasisGgmlLayout input_layout,
    cudaStream_t main_stream
) {
    return append_prefill_chunk_impl(layer, k_dev, v_dev, OasisGgmlDType::F32, start_pos, n_tokens, input_layout, main_stream);
}

OasisGgmlStatus OasisGgmlPool::append_prefill_chunk_impl(
    int32_t layer,
    const void* k_dev,
    const void* v_dev,
    OasisGgmlDType input_dtype,
    int32_t start_pos,
    int32_t n_tokens,
    OasisGgmlLayout input_layout,
    cudaStream_t main_stream
) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (n_tokens < 0) {
        last_error_ = "append_prefill_chunk: negative n_tokens";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (n_tokens == 0) return OasisGgmlStatus::OK;
    const bool is_shared = cfg_.is_shared_layer(layer);
    if (is_shared) {
        if (k_dev != nullptr || v_dev != nullptr) {
            last_error_ = "append_prefill_chunk: shared layer expects null k_dev and v_dev";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    } else if (k_dev == nullptr || v_dev == nullptr) {
        last_error_ = "append_prefill_chunk: null k_dev or v_dev";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(append_prefill_chunk)");

    vs = wait_layer_ready(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;
    vs = sync_layer_host_state_if_dirty(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    auto& st = layers_[static_cast<size_t>(layer)];
    if (start_pos != st.seq_len || start_pos + n_tokens > cfg_.max_seq_len) {
        last_error_ = "append_prefill_chunk: start_pos != seq_len or exceeds max_seq_len";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }

    if (is_shared) {
        const int32_t src_l = st.kv_source_layer;
        vs = wait_layer_ready(src_l, main_stream);
        if (vs != OasisGgmlStatus::OK) return vs;
        vs = sync_layer_host_state_if_dirty(src_l, main_stream);
        if (vs != OasisGgmlStatus::OK) return vs;
        const auto& src = layers_[static_cast<size_t>(src_l)];
        if (src.seq_len != start_pos + n_tokens) {
            last_error_ = "append_prefill_chunk: shared layer source must commit prefill chunk before shared layer";
            return OasisGgmlStatus::OUT_OF_RANGE;
        }
        const int32_t H_kv = cfg_.n_head_kv;
        const int32_t W = cfg_.resident_blocks();
        const int32_t M = cfg_.max_blocks();
        cudaError_t err = cudaMemcpyAsync(st.hot_k, src.hot_k, static_cast<size_t>(cfg_.hot_slab_bytes()),
                                          cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "prefill_shared(hot_k)");
        err = cudaMemcpyAsync(st.hot_v, src.hot_v, static_cast<size_t>(cfg_.hot_slab_bytes()),
                              cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "prefill_shared(hot_v)");
        err = cudaMemcpyAsync(st.gpu_to_cpu, src.gpu_to_cpu, static_cast<size_t>(H_kv * W) * sizeof(int32_t),
                              cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "prefill_shared(gpu_to_cpu)");
        err = cudaMemcpyAsync(st.cpu_to_gpu, src.cpu_to_gpu, static_cast<size_t>(H_kv * M) * sizeof(int32_t),
                              cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "prefill_shared(cpu_to_gpu)");
        err = cudaMemcpyAsync(st.last_selected_step, src.last_selected_step,
                              static_cast<size_t>(H_kv * W) * sizeof(int64_t),
                              cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "prefill_shared(lrs)");

        st.seq_len = src.seq_len;
        st.flushed_blks = src.flushed_blks;
        set_i32_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_seq_len, st.seq_len);
        err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "set_i32_scalar_kernel(append_prefill_shared)");
        return refresh_mask(layer, main_stream);
    }

    const int32_t H_kv = cfg_.n_head_kv;
    const int32_t D = cfg_.head_dim;
    const int32_t B = cfg_.block_size;

    const int64_t in_head_stride = (input_layout == OasisGgmlLayout::GGML_HND)
        ? (static_cast<int64_t>(n_tokens) * D)
        : static_cast<int64_t>(D);
    const int64_t in_tok_stride = (input_layout == OasisGgmlLayout::GGML_HND)
        ? static_cast<int64_t>(D)
        : (static_cast<int64_t>(H_kv) * D);

    int32_t cur_pos = start_pos;
    int32_t in_off = 0;
    int32_t rem = n_tokens;

    const int64_t hd_total = static_cast<int64_t>(H_kv) * D;
    const unsigned int hd_threads = 256;
    const unsigned int hd_blocks = static_cast<unsigned int>((hd_total + hd_threads - 1) / hd_threads);

    auto launch_partial = [&](int32_t in_tok_start, int32_t blk, int32_t off_start,
                              int32_t count, int32_t dst_slot, bool zero_tail) -> OasisGgmlStatus {
        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            if (input_dtype == OasisGgmlDType::F32) {
                dispatch_append_partial<__half, float>(
                    cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                    in_tok_start, blk, off_start, count, dst_slot, zero_tail,
                    hd_blocks, hd_threads, main_stream
                );
            } else if (input_dtype == OasisGgmlDType::F16) {
                dispatch_append_partial<__half, __half>(
                    cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                    in_tok_start, blk, off_start, count, dst_slot, zero_tail,
                    hd_blocks, hd_threads, main_stream
                );
            } else {
                dispatch_append_partial<__half, oasis_bf16>(
                    cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                    in_tok_start, blk, off_start, count, dst_slot, zero_tail,
                    hd_blocks, hd_threads, main_stream
                );
            }
        } else {
            if (input_dtype == OasisGgmlDType::F32) {
                dispatch_append_partial<oasis_bf16, float>(
                    cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                    in_tok_start, blk, off_start, count, dst_slot, zero_tail,
                    hd_blocks, hd_threads, main_stream
                );
            } else if (input_dtype == OasisGgmlDType::BF16) {
                dispatch_append_partial<oasis_bf16, oasis_bf16>(
                    cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                    in_tok_start, blk, off_start, count, dst_slot, zero_tail,
                    hd_blocks, hd_threads, main_stream
                );
            } else {
                dispatch_append_partial<oasis_bf16, __half>(
                    cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                    in_tok_start, blk, off_start, count, dst_slot, zero_tail,
                    hd_blocks, hd_threads, main_stream
                );
            }
        }
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return set_cuda_error(e, "append_partial_block_kernel");
        return OasisGgmlStatus::OK;
    };

    // Step 1: If starting on a non-zero block boundary, close & rotate previous open block first
    if (cur_pos > 0 && (cur_pos % B) == 0) {
        vs = begin_new_block(layer, cur_pos / B, main_stream);
        if (vs != OasisGgmlStatus::OK) return vs;
    }

    // Step 2: Finish leading partial block if unaligned
    if ((cur_pos % B) != 0) {
        int32_t blk0 = cur_pos / B;
        int32_t off0 = cur_pos - blk0 * B;
        int32_t lead = std::min(rem, B - off0);
        int32_t slot0 = (blk0 < cfg_.sink_blocks) ? blk0 : cfg_.tail_slot();
        vs = launch_partial(in_off, blk0, off0, lead, slot0, false);
        if (vs != OasisGgmlStatus::OK) return vs;

        cur_pos += lead;
        in_off += lead;
        rem -= lead;

        if (rem > 0) {
            // Block blk0 is now full and more tokens follow -> flush, rotate, zero, seal, rebind
            vs = begin_new_block(layer, cur_pos / B, main_stream);
            if (vs != OasisGgmlStatus::OK) return vs;
        }
    }

    // Step 3: Process aligned full blocks + trailing partial block
    if (rem > 0) {
        const int32_t b_first = cur_pos / B;
        const int32_t n_full = rem / B;
        const int32_t trail = rem - n_full * B;
        const int32_t final_len = start_pos + n_tokens;
        const int32_t final_n_blks = (final_len + B - 1) / B;

        if (n_full > 0) {
            // 3a) Parallel quantize + index seal (Quest INT8 or SphereIndex INT4) for all full blocks
            auto launch_prefill_full = [&](int8_t* dst_k, int8_t* dst_v, float* dst_ks, float* dst_vs,
                                           int32_t cpu_M, int32_t tok_start, int32_t idx_b0,
                                           int32_t cpu_b0, int32_t count_blks) -> OasisGgmlStatus {
                if (input_dtype == OasisGgmlDType::F32) {
                    dispatch_prefill_full<float>(
                        cfg_, st, d_wht_signs_, dst_k, dst_v, dst_ks, dst_vs, cpu_M,
                        k_dev, v_dev, in_head_stride, in_tok_stride,
                        tok_start, idx_b0, cpu_b0, count_blks, main_stream
                    );
                } else if (input_dtype == OasisGgmlDType::F16) {
                    dispatch_prefill_full<__half>(
                        cfg_, st, d_wht_signs_, dst_k, dst_v, dst_ks, dst_vs, cpu_M,
                        k_dev, v_dev, in_head_stride, in_tok_stride,
                        tok_start, idx_b0, cpu_b0, count_blks, main_stream
                    );
                } else {
                    dispatch_prefill_full<oasis_bf16>(
                        cfg_, st, d_wht_signs_, dst_k, dst_v, dst_ks, dst_vs, cpu_M,
                        k_dev, v_dev, in_head_stride, in_tok_stride,
                        tok_start, idx_b0, cpu_b0, count_blks, main_stream
                    );
                }
                cudaError_t ce = cudaGetLastError();
                if (ce != cudaSuccess) return set_cuda_error(ce, "prefill_full_blocks_host_and_index_kernel");
                return OasisGgmlStatus::OK;
            };

            if (use_uva_) {
                vs = launch_prefill_full(
                    st.dev_host_k_i8, st.dev_host_v_i8, st.dev_host_k_scale, st.dev_host_v_scale,
                    cfg_.max_blocks(), in_off, b_first, b_first, n_full);
                if (vs != OasisGgmlStatus::OK) return vs;
            } else {
                const size_t blk_kv_bytes = static_cast<size_t>(B) * cfg_.host_kv_dim() * sizeof(int8_t);
                const size_t blk_sc_bytes = static_cast<size_t>(B) * sizeof(float);
                const size_t host_kv_pitch = static_cast<size_t>(cfg_.max_blocks()) * blk_kv_bytes;
                const size_t host_sc_pitch = static_cast<size_t>(cfg_.max_blocks()) * blk_sc_bytes;
                for (int32_t tile_off = 0; tile_off < n_full; tile_off += prefill_tile_blocks_) {
                    const int32_t cur_n = std::min(prefill_tile_blocks_, n_full - tile_off);
                    vs = launch_prefill_full(
                        stage_tile_k_i8_, stage_tile_v_i8_, stage_tile_k_scale_, stage_tile_v_scale_,
                        cur_n, in_off + tile_off * B, b_first + tile_off, 0, cur_n);
                    if (vs != OasisGgmlStatus::OK) return vs;

                    const size_t tile_kv_w = static_cast<size_t>(cur_n) * blk_kv_bytes;
                    const size_t tile_sc_w = static_cast<size_t>(cur_n) * blk_sc_bytes;
                    const size_t dst_kv_off = static_cast<size_t>(b_first + tile_off) * blk_kv_bytes;
                    const size_t dst_sc_off = static_cast<size_t>(b_first + tile_off) * blk_sc_bytes;

                    cudaError_t ce = cudaMemcpy2DAsync(
                        st.host_k_i8 + dst_kv_off, host_kv_pitch, stage_tile_k_i8_, tile_kv_w,
                        tile_kv_w, static_cast<size_t>(H_kv), cudaMemcpyDeviceToHost, main_stream);
                    if (ce != cudaSuccess) return set_cuda_error(ce, "cudaMemcpy2DAsync(prefill_k_i8)");
                    ce = cudaMemcpy2DAsync(
                        st.host_v_i8 + dst_kv_off, host_kv_pitch, stage_tile_v_i8_, tile_kv_w,
                        tile_kv_w, static_cast<size_t>(H_kv), cudaMemcpyDeviceToHost, main_stream);
                    if (ce != cudaSuccess) return set_cuda_error(ce, "cudaMemcpy2DAsync(prefill_v_i8)");
                    ce = cudaMemcpy2DAsync(
                        reinterpret_cast<uint8_t*>(st.host_k_scale) + dst_sc_off, host_sc_pitch,
                        stage_tile_k_scale_, tile_sc_w,
                        tile_sc_w, static_cast<size_t>(H_kv), cudaMemcpyDeviceToHost, main_stream);
                    if (ce != cudaSuccess) return set_cuda_error(ce, "cudaMemcpy2DAsync(prefill_k_scale)");
                    ce = cudaMemcpy2DAsync(
                        reinterpret_cast<uint8_t*>(st.host_v_scale) + dst_sc_off, host_sc_pitch,
                        stage_tile_v_scale_, tile_sc_w,
                        tile_sc_w, static_cast<size_t>(H_kv), cudaMemcpyDeviceToHost, main_stream);
                    if (ce != cudaSuccess) return set_cuda_error(ce, "cudaMemcpy2DAsync(prefill_v_scale)");
                }
            }

            cudaError_t e = cudaSuccess;

            // 3b) Populate hot-slab slots (sink, initial sparse, local ring, and tail if trail==0)
            if (cfg_.kv_dtype == OasisGgmlDType::F16) {
                if (input_dtype == OasisGgmlDType::F32) {
                    dispatch_prefill_populate<__half, float>(
                        cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                        in_off, b_first, n_full, final_n_blks, trail, main_stream
                    );
                } else if (input_dtype == OasisGgmlDType::F16) {
                    dispatch_prefill_populate<__half, __half>(
                        cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                        in_off, b_first, n_full, final_n_blks, trail, main_stream
                    );
                } else {
                    dispatch_prefill_populate<__half, oasis_bf16>(
                        cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                        in_off, b_first, n_full, final_n_blks, trail, main_stream
                    );
                }
            } else {
                if (input_dtype == OasisGgmlDType::F32) {
                    dispatch_prefill_populate<oasis_bf16, float>(
                        cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                        in_off, b_first, n_full, final_n_blks, trail, main_stream
                    );
                } else if (input_dtype == OasisGgmlDType::BF16) {
                    dispatch_prefill_populate<oasis_bf16, oasis_bf16>(
                        cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                        in_off, b_first, n_full, final_n_blks, trail, main_stream
                    );
                } else {
                    dispatch_prefill_populate<oasis_bf16, __half>(
                        cfg_, st, k_dev, v_dev, in_head_stride, in_tok_stride,
                        in_off, b_first, n_full, final_n_blks, trail, main_stream
                    );
                }
            }
            e = cudaGetLastError();
            if (e != cudaSuccess) return set_cuda_error(e, "prefill_populate_hot_slab_kernel");
            st.flushed_blks = std::max(st.flushed_blks, b_first + n_full);
        }

        // 3c) Trailing partial block (1..B-1 tokens)
        if (trail > 0) {
            int32_t tail_blk = b_first + n_full;
            int32_t tail_dst = (tail_blk < cfg_.sink_blocks) ? tail_blk : cfg_.tail_slot();
            vs = launch_partial(in_off + n_full * B, tail_blk, 0, trail, tail_dst, true);
            if (vs != OasisGgmlStatus::OK) return vs;
        }
    }

    st.seq_len = start_pos + n_tokens;
    set_i32_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_seq_len, st.seq_len);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "set_i32_scalar_kernel(append_prefill)");
    return refresh_mask(layer, main_stream);
}

OasisGgmlStatus OasisGgmlPool::ensure_prefill_scratch(
    int32_t min_tokens,
    void** out_k,
    void** out_v,
    int32_t* out_cap_tokens
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (min_tokens <= 0 || out_k == nullptr || out_v == nullptr) {
        last_error_ = "ensure_prefill_scratch: invalid arguments";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const int32_t req_tokens = ((min_tokens + 255) / 256) * 256;
    if (req_tokens > prefill_scratch_cap_tokens_ ||
        prefill_scratch_k_ == nullptr || prefill_scratch_v_ == nullptr) {
        ScopedCudaDevice dev_guard(cfg_.device_id);
        if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(ensure_prefill_scratch)");

        if (prefill_scratch_k_ != nullptr || prefill_scratch_v_ != nullptr) {
            cudaError_t sync_err = cudaDeviceSynchronize();
            if (sync_err != cudaSuccess) return set_cuda_error(sync_err, "cudaDeviceSynchronize(grow_prefill_scratch)");
            if (prefill_scratch_k_) {
                (void) cudaFree(prefill_scratch_k_);
                prefill_scratch_k_ = nullptr;
            }
            if (prefill_scratch_v_) {
                (void) cudaFree(prefill_scratch_v_);
                prefill_scratch_v_ = nullptr;
            }
            prefill_scratch_cap_tokens_ = 0;
        }

        const size_t bytes = static_cast<size_t>(cfg_.n_head_kv) * req_tokens * cfg_.head_dim * 2u;
        void* new_k = nullptr;
        void* new_v = nullptr;
        cudaError_t err = cudaMalloc(&new_k, bytes);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMalloc(prefill_scratch_k)");
        err = cudaMalloc(&new_v, bytes);
        if (err != cudaSuccess) {
            (void) cudaFree(new_k);
            return set_cuda_error(err, "cudaMalloc(prefill_scratch_v)");
        }
        prefill_scratch_k_ = new_k;
        prefill_scratch_v_ = new_v;
        prefill_scratch_cap_tokens_ = req_tokens;
    }

    *out_k = prefill_scratch_k_;
    *out_v = prefill_scratch_v_;
    if (out_cap_tokens != nullptr) {
        *out_cap_tokens = prefill_scratch_cap_tokens_;
    }
    return OasisGgmlStatus::OK;
}

void OasisGgmlPool::release_prefill_scratch(cudaStream_t stream) {
    if (prefill_scratch_k_ == nullptr && prefill_scratch_v_ == nullptr) {
        prefill_scratch_cap_tokens_ = 0;
        return;
    }
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (stream != nullptr) {
        (void) cudaStreamSynchronize(stream);
    } else {
        (void) cudaDeviceSynchronize();
    }
    if (prefill_scratch_k_) {
        (void) cudaFree(prefill_scratch_k_);
        prefill_scratch_k_ = nullptr;
    }
    if (prefill_scratch_v_) {
        (void) cudaFree(prefill_scratch_v_);
        prefill_scratch_v_ = nullptr;
    }
    prefill_scratch_cap_tokens_ = 0;
}

OasisGgmlStatus OasisGgmlPool::prefill_materialize_layer_f32(
    int32_t layer,
    const float* k_cur_dev,
    const float* v_cur_dev,
    int32_t start_pos,
    int32_t n_tokens,
    int32_t total_kv_len,
    OasisGgmlLayout input_layout,
    void* dst_k_dev,
    void* dst_v_dev,
    cudaStream_t main_stream
) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;
    const bool is_shared = cfg_.is_shared_layer(layer);
    if (dst_k_dev == nullptr || dst_v_dev == nullptr) {
        last_error_ = "prefill_materialize_layer_f32: null dst pointer";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (is_shared) {
        if (k_cur_dev != nullptr || v_cur_dev != nullptr) {
            last_error_ = "prefill_materialize_layer_f32: shared layer expects null k_cur_dev and v_cur_dev";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    } else if (k_cur_dev == nullptr || v_cur_dev == nullptr) {
        last_error_ = "prefill_materialize_layer_f32: null pointer";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (start_pos < 0 || n_tokens <= 0 || total_kv_len < start_pos + n_tokens) {
        last_error_ = "prefill_materialize_layer_f32: invalid start_pos/n_tokens/total_kv_len";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(prefill_materialize)");

    vs = wait_layer_ready(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;
    vs = sync_layer_host_state_if_dirty(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    auto& st = layers_[static_cast<size_t>(layer)];
    if (start_pos != st.seq_len || start_pos + n_tokens > cfg_.max_seq_len) {
        last_error_ = "prefill_materialize_layer_f32: start_pos != seq_len or exceeds max_seq_len";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }

    const OasisGgmlLayerState* read_st = &st;
    int32_t mat_start_pos = start_pos;
    int32_t mat_n_tokens  = n_tokens;
    if (is_shared) {
        // Owner layer already committed [0 .. start_pos + n_tokens) into host_* + owner open tail.
        const int32_t src_l = st.kv_source_layer;
        vs = sync_layer_host_state_if_dirty(src_l, main_stream);
        if (vs != OasisGgmlStatus::OK) return vs;
        const auto& src = layers_[static_cast<size_t>(src_l)];
        if (src.seq_len != start_pos + n_tokens) {
            last_error_ = "prefill_materialize_layer_f32: shared layer source must commit chunk before shared layer";
            return OasisGgmlStatus::OUT_OF_RANGE;
        }
        read_st = &src;
        mat_start_pos = start_pos + n_tokens;
        mat_n_tokens = 0;
    }

    const int32_t B = cfg_.block_size;
    // Bound shared-layer cold prefix reads strictly by the owner's `flushed_blks`: when an owner
    // completes an exact block boundary at the end of a prefill chunk (e.g. 13 + 3 = 16 tokens),
    // that completed block remains in the owner's hot open slot until the next token/chunk flushes it.
    const int32_t full_blks = is_shared
        ? std::min(mat_start_pos / B, read_st->flushed_blks)
        : (mat_start_pos / B);
    const int32_t full_prefix_tokens = full_blks * B;
    if (mat_start_pos - full_prefix_tokens > B) {
        last_error_ = "prefill_materialize_layer_f32: owner flushed_blks lagged more than one block behind seq_len";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }
    const int32_t open_slot = (full_blks < cfg_.sink_blocks) ? full_blks : cfg_.tail_slot();

    const int64_t in_head_stride = (input_layout == OasisGgmlLayout::GGML_HND)
        ? (static_cast<int64_t>(n_tokens) * cfg_.head_dim)
        : static_cast<int64_t>(cfg_.head_dim);
    const int64_t in_tok_stride = (input_layout == OasisGgmlLayout::GGML_HND)
        ? static_cast<int64_t>(cfg_.head_dim)
        : (static_cast<int64_t>(cfg_.n_head_kv) * cfg_.head_dim);

    if (use_uva_) {
        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            dispatch_prefill_materialize<__half, float>(
                cfg_, *read_st, d_wht_signs_, k_cur_dev, v_cur_dev,
                mat_start_pos, mat_n_tokens, total_kv_len,
                full_prefix_tokens, open_slot,
                in_head_stride, in_tok_stride,
                dst_k_dev, dst_v_dev, main_stream);
        } else {
            dispatch_prefill_materialize<oasis_bf16, float>(
                cfg_, *read_st, d_wht_signs_, k_cur_dev, v_cur_dev,
                mat_start_pos, mat_n_tokens, total_kv_len,
                full_prefix_tokens, open_slot,
                in_head_stride, in_tok_stride,
                dst_k_dev, dst_v_dev, main_stream);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "materialize_full_prefix_and_append_cur_kernel");
        return OasisGgmlStatus::OK;
    }

    // Non-UVA fallback: stream full prefix blocks from pinned host KV via GPU tile staging,
    // then materialize open-tail + current chunk + zero pad.
    const size_t blk_kv_bytes = static_cast<size_t>(B) * cfg_.host_kv_dim() * sizeof(int8_t);
    const size_t blk_sc_bytes = static_cast<size_t>(B) * sizeof(float);
    const size_t host_kv_pitch = static_cast<size_t>(cfg_.max_blocks()) * blk_kv_bytes;
    const size_t host_sc_pitch = static_cast<size_t>(cfg_.max_blocks()) * blk_sc_bytes;
    const size_t H_kv = static_cast<size_t>(cfg_.n_head_kv);

    for (int32_t tb = 0; tb < full_blks; tb += prefill_tile_blocks_) {
        const int32_t cur_n = std::min(prefill_tile_blocks_, full_blks - tb);
        const size_t tile_kv_w = static_cast<size_t>(cur_n) * blk_kv_bytes;
        const size_t tile_sc_w = static_cast<size_t>(cur_n) * blk_sc_bytes;
        const size_t src_kv_off = static_cast<size_t>(tb) * blk_kv_bytes;
        const size_t src_sc_off = static_cast<size_t>(tb) * blk_sc_bytes;

        cudaError_t err = cudaMemcpy2DAsync(
            stage_tile_k_i8_, tile_kv_w, read_st->host_k_i8 + src_kv_off, host_kv_pitch,
            tile_kv_w, H_kv, cudaMemcpyHostToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy2DAsync(mat_k_i8)");
        err = cudaMemcpy2DAsync(
            stage_tile_v_i8_, tile_kv_w, read_st->host_v_i8 + src_kv_off, host_kv_pitch,
            tile_kv_w, H_kv, cudaMemcpyHostToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy2DAsync(mat_v_i8)");
        err = cudaMemcpy2DAsync(
            stage_tile_k_scale_, tile_sc_w,
            reinterpret_cast<const uint8_t*>(read_st->host_k_scale) + src_sc_off, host_sc_pitch,
            tile_sc_w, H_kv, cudaMemcpyHostToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy2DAsync(mat_k_scale)");
        err = cudaMemcpy2DAsync(
            stage_tile_v_scale_, tile_sc_w,
            reinterpret_cast<const uint8_t*>(read_st->host_v_scale) + src_sc_off, host_sc_pitch,
            tile_sc_w, H_kv, cudaMemcpyHostToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpy2DAsync(mat_v_scale)");

        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            dispatch_dequant_prefix_tile<__half>(
                cfg_, d_wht_signs_, stage_tile_k_i8_, stage_tile_v_i8_, stage_tile_k_scale_, stage_tile_v_scale_,
                cur_n, tb * B, total_kv_len, dst_k_dev, dst_v_dev, main_stream);
        } else {
            dispatch_dequant_prefix_tile<oasis_bf16>(
                cfg_, d_wht_signs_, stage_tile_k_i8_, stage_tile_v_i8_, stage_tile_k_scale_, stage_tile_v_scale_,
                cur_n, tb * B, total_kv_len, dst_k_dev, dst_v_dev, main_stream);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "dequant_prefix_tile_to_scratch_kernel");
    }

    if (cfg_.kv_dtype == OasisGgmlDType::F16) {
        dispatch_materialize_tail_and_cur<__half, float>(
            cfg_, *read_st, k_cur_dev, v_cur_dev,
            full_prefix_tokens, mat_start_pos, mat_n_tokens, total_kv_len, open_slot,
            in_head_stride, in_tok_stride, dst_k_dev, dst_v_dev, main_stream);
    } else {
        dispatch_materialize_tail_and_cur<oasis_bf16, float>(
            cfg_, *read_st, k_cur_dev, v_cur_dev,
            full_prefix_tokens, mat_start_pos, mat_n_tokens, total_kv_len, open_slot,
            in_head_stride, in_tok_stride, dst_k_dev, dst_v_dev, main_stream);
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "materialize_tail_and_cur_kernel");
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::score_layer_index_impl(
    int32_t layer,
    const void* q_dev,
    OasisGgmlDType q_dtype,
    float* scores_out_dev,
    const int32_t* d_seq_len_ptr,
    cudaStream_t stream
) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (q_dev == nullptr || scores_out_dev == nullptr) {
        last_error_ = "score_layer_index: null pointer";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(score_layer_index)");

    if (d_seq_len_ptr == nullptr) {
        vs = sync_layer_host_state_if_dirty(layer, stream);
        if (vs != OasisGgmlStatus::OK) return vs;
    }

    auto& st = layers_[static_cast<size_t>(layer)];
    const int32_t M = cfg_.max_blocks();
    const int32_t B = cfg_.block_size;

    const int32_t n_blks = (st.seq_len + B - 1) / B;
    const int32_t elig_start = cfg_.sink_blocks;
    int32_t elig_end = n_blks - cfg_.local_blocks;
    if (elig_end < 0) elig_end = 0;
    if (elig_end > M) elig_end = M;

    const int32_t gqa_mode = (cfg_.gqa_reduce == OasisGgmlGqaReduce::MAX) ? 0 : 1;

    if (cfg_.index_mode == OasisIndexMode::SPHERE_INT4) {
        if (q_dtype == OasisGgmlDType::F32) {
            dispatch_sphere_score<float>(cfg_, st, d_wht_signs_, q_dev, scores_out_dev, elig_start, elig_end, d_seq_len_ptr, gqa_mode, stream);
        } else if (q_dtype == OasisGgmlDType::F16) {
            dispatch_sphere_score<__half>(cfg_, st, d_wht_signs_, q_dev, scores_out_dev, elig_start, elig_end, d_seq_len_ptr, gqa_mode, stream);
        } else {
            dispatch_sphere_score<oasis_bf16>(cfg_, st, d_wht_signs_, q_dev, scores_out_dev, elig_start, elig_end, d_seq_len_ptr, gqa_mode, stream);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "sphere_score_blocks_int4_kernel");
        return OasisGgmlStatus::OK;
    }

    if (q_dtype == OasisGgmlDType::F32) {
        dispatch_quest_score<float>(cfg_, st, q_dev, scores_out_dev, elig_start, elig_end, d_seq_len_ptr, gqa_mode, stream);
    } else if (q_dtype == OasisGgmlDType::F16) {
        dispatch_quest_score<__half>(cfg_, st, q_dev, scores_out_dev, elig_start, elig_end, d_seq_len_ptr, gqa_mode, stream);
    } else {
        dispatch_quest_score<oasis_bf16>(cfg_, st, q_dev, scores_out_dev, elig_start, elig_end, d_seq_len_ptr, gqa_mode, stream);
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "quest_score_int8_kernel");
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::score_layer_index(
    int32_t layer,
    const void* q_dev,
    float* scores_out_dev,
    cudaStream_t stream
) {
    return score_layer_index_impl(layer, q_dev, cfg_.kv_dtype, scores_out_dev, nullptr, stream);
}

OasisGgmlStatus OasisGgmlPool::score_layer_index_f32(
    int32_t layer,
    const float* q_dev,
    float* scores_out_dev,
    cudaStream_t stream
) {
    return score_layer_index_impl(layer, q_dev, OasisGgmlDType::F32, scores_out_dev, nullptr, stream);
}

OasisGgmlStatus OasisGgmlPool::score_layer_quest_int8(
    int32_t layer,
    const void* q_dev,
    float* scores_out_dev,
    cudaStream_t stream
) {
    return score_layer_index_impl(layer, q_dev, cfg_.kv_dtype, scores_out_dev, nullptr, stream);
}

OasisGgmlStatus OasisGgmlPool::score_layer_quest_int8_f32(
    int32_t layer,
    const float* q_dev,
    float* scores_out_dev,
    cudaStream_t stream
) {
    return score_layer_index_impl(layer, q_dev, OasisGgmlDType::F32, scores_out_dev, nullptr, stream);
}

OasisGgmlStatus OasisGgmlPool::run_delta_select_from_scores(
    int32_t layer,
    const float* scores_dev,
    int32_t elig_start,
    int32_t elig_end,
    int64_t step,
    cudaStream_t stream
) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (scores_dev == nullptr) {
        last_error_ = "run_delta_select_from_scores: null scores_dev";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(run_delta_select)");

    vs = wait_layer_ready(layer, stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    auto& st = layers_[static_cast<size_t>(layer)];
    topk_delta_select_evict_rebind_kernel<<<static_cast<unsigned int>(cfg_.n_head_kv), 256, 0, stream>>>(
        scores_dev,
        st.gpu_to_cpu,
        st.cpu_to_gpu,
        st.last_selected_step,
        st.src_cpu_blocks,
        st.dst_gpu_slots,
        st.admit_valid,
        st.topk_blocks,
        st.admitted_counter,
        cfg_.n_head_kv,
        cfg_.max_blocks(),
        cfg_.resident_blocks(),
        cfg_.block_size,
        cfg_.local_blocks,
        cfg_.sink_blocks,
        cfg_.local_slot_start(),
        elig_start,
        elig_end,
        nullptr,
        nullptr,
        cfg_.transfer_cap_c,
        step,
        st.retrieval_head_mask
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "topk_delta_select_evict_rebind_kernel");
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::submit_lookahead_impl(
    int32_t layer,
    const void* q_dev,
    OasisGgmlDType q_dtype,
    cudaStream_t main_stream,
    int32_t cap_override
) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (q_dev == nullptr) {
        last_error_ = "submit_lookahead: null q_dev";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(submit_lookahead)");

    // Always join any prior in-flight lookahead on this layer BEFORE checking skip path
    // or overwriting q_staging, so repeated back-to-back calls are 100% race-free.
    vs = wait_layer_ready(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;
    vs = sync_layer_host_state_if_dirty(layer, main_stream);
    if (vs != OasisGgmlStatus::OK) return vs;

    auto& st = layers_[static_cast<size_t>(layer)];
    st.step += 1;
    set_i64_scalar_kernel<<<1, 1, 0, main_stream>>>(st.d_step, st.step);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "set_i64_scalar_kernel(submit_lookahead)");

    const int32_t B = cfg_.block_size;
    const int32_t n_blks = (st.seq_len + B - 1) / B;
    const int32_t elig_start = cfg_.sink_blocks;
    int32_t elig_end = n_blks - cfg_.local_blocks;
    if (elig_end > cfg_.max_blocks()) elig_end = cfg_.max_blocks();

    const int32_t eff_cap = (cap_override >= 0)
        ? std::min<int32_t>(cap_override, kMaxTransferCap)
        : cfg_.transfer_cap_c;

    // Fast skip when no blocks have spilled out of the local window yet, sparse/C disabled,
    // or all KV heads in this layer are local-only (n_ret_heads == 0, safe for all H_kv).
    const int32_t n_ret_heads = count_retrieval_heads(st.retrieval_head_mask, cfg_.n_head_kv);
    if (elig_end <= elig_start || cfg_.sparse_blocks <= 0 || eff_cap <= 0 || n_ret_heads == 0) {
        st.lookahead_pending = false;
        return OasisGgmlStatus::OK;
    }

    // Reject CUDA stream capture before submitting any eager non-UVA host callback work.
    if (!use_uva_) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(main_stream, &cap_status) == cudaSuccess &&
            cap_status != cudaStreamCaptureStatusNone) {
            last_error_ = "submit_lookahead: eager non-UVA lookahead cannot run inside CUDA graph capture";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
    }

    // 1) Snapshot q_dev into per-layer staging buffer on main_stream so ggml graph
    //    scratch reuse across layers can NEVER clobber q before bg_stream reads it.
    const size_t q_elem_bytes = (q_dtype == OasisGgmlDType::F32) ? sizeof(float) : 2u;
    const size_t q_bytes = static_cast<size_t>(cfg_.n_head_q) * cfg_.head_dim * q_elem_bytes;
    err = cudaMemcpyAsync(st.q_staging, q_dev, q_bytes, cudaMemcpyDeviceToDevice, main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(q_staging)");

    // 2) Record event on main_stream (guarantees both q_staging ready AND ggml FA finished reading hot_k/v)
    err = cudaEventRecord(st.q_ready_event, main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(q_ready_event)");

    // 3) bg_stream waits for main_stream's q_ready_event
    err = cudaStreamWaitEvent(bg_stream_, st.q_ready_event, 0);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamWaitEvent(bg_stream)");

    // 4) Run Quest INT8 or SphereIndex INT4 scoring into shared_scores_scratch_ on bg_stream
    vs = score_layer_index_impl(layer, st.q_staging, q_dtype, shared_scores_scratch_, nullptr, bg_stream_);
    if (vs != OasisGgmlStatus::OK) return vs;

    // 5) Fused Radix Top-K + Bitonic Sort + SMEM-staged Delta Select + Capped LRS Eviction + Rebind
    topk_delta_select_evict_rebind_kernel<<<static_cast<unsigned int>(cfg_.n_head_kv), 256, 0, bg_stream_>>>(
        shared_scores_scratch_,
        st.gpu_to_cpu,
        st.cpu_to_gpu,
        st.last_selected_step,
        st.src_cpu_blocks,
        st.dst_gpu_slots,
        st.admit_valid,
        st.topk_blocks,
        st.admitted_counter,
        cfg_.n_head_kv,
        cfg_.max_blocks(),
        cfg_.resident_blocks(),
        cfg_.block_size,
        cfg_.local_blocks,
        cfg_.sink_blocks,
        cfg_.local_slot_start(),
        elig_start,
        elig_end,
        nullptr,
        nullptr,
        eff_cap,
        st.step,
        st.retrieval_head_mask,
        cfg_.successor_cofetch
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "topk_delta_select_evict_rebind_kernel");

    // 6) Zero-copy UVA pinned host KV -> GPU hot-slab gather (untouched zero-overhead fast path),
    //    OR async double-buffered non-UVA pinned-staging ring [2] on bg_copy_stream_ with event
    //    handoff (zero main-stream or calling-thread cudaStreamSynchronize stalls!).
    if (use_uva_) {
        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            dispatch_uva_gather<__half>(cfg_, st, d_wht_signs_, eff_cap, bg_stream_);
        } else {
            dispatch_uva_gather<oasis_bf16>(cfg_, st, d_wht_signs_, eff_cap, bg_stream_);
        }
        err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "uva_gather_hot_slab_kernel");

        // 7) Refresh GQA FP16 attention mask
        vs = refresh_mask(layer, bg_stream_);
        if (vs != OasisGgmlStatus::OK) return vs;

        // 8) Record completion event on bg_stream
        err = cudaEventRecord(st.ready_event, bg_stream_);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(ready_event)");
        st.lookahead_pending = true;
        return OasisGgmlStatus::OK;
    }

    // Async double-buffered non-UVA gather on bg_copy_stream_ overlapped with bg_stream_ & main_stream:
    //   bg_stream_:      [Score + TopK] -> record(stage_plan_ready_event_[ring]) -> next layer immediately!
    //   bg_copy_stream_: wait(stage_plan_ready_event_[ring]) -> D2H plan -> cudaLaunchHostFunc(pack)
    //                    -> H2D staged KV -> staged_gather -> refresh_mask -> record(st.ready_event)
    const int32_t ring = non_uva_ring_idx_ & 1;
    non_uva_ring_idx_ ^= 1;

    err = cudaEventRecord(stage_plan_ready_event_[ring], bg_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(stage_plan_ready)");
    err = cudaStreamWaitEvent(bg_copy_stream_, stage_plan_ready_event_[ring], 0);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamWaitEvent(bg_copy_plan_ready)");

    const int32_t n_plan_tasks = cfg_.n_head_kv * eff_cap;
    // deliberate: fixed async H2D of n_ret_heads * eff_cap avoids a CPU sync stall on bg_copy_stream_
    // while skipping all unused local-only head lanes; exact 0-miss H2D skip requires UVA or host sync.
    const int32_t n_h2d_tasks = n_ret_heads * eff_cap;
    const size_t blk_elems = static_cast<size_t>(B) * cfg_.host_kv_dim();
    const size_t blk_sc_elems = static_cast<size_t>(B);
    const size_t n_plan = static_cast<size_t>(n_plan_tasks);
    const size_t n_h2d = static_cast<size_t>(n_h2d_tasks);

    err = cudaMemcpyAsync(stage_plan_host_src_[ring], st.src_cpu_blocks,
                          n_plan * sizeof(int32_t), cudaMemcpyDeviceToHost, bg_copy_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(plan_src)");
    err = cudaMemcpyAsync(stage_plan_host_dst_[ring], st.dst_gpu_slots,
                          n_plan * sizeof(int32_t), cudaMemcpyDeviceToHost, bg_copy_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(plan_dst)");
    err = cudaMemcpyAsync(stage_plan_host_valid_[ring], st.admit_valid,
                          n_plan * sizeof(uint8_t), cudaMemcpyDeviceToHost, bg_copy_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(plan_valid)");

    auto* tracker = static_cast<NonUvaPackTracker*>(non_uva_pack_tracker_);
    auto pack_ptr = std::make_unique<NonUvaPackArgs>();
    pack_ptr->plan_src = stage_plan_host_src_[ring];
    pack_ptr->plan_dst = stage_plan_host_dst_[ring];
    pack_ptr->plan_valid = stage_plan_host_valid_[ring];
    pack_ptr->host_k_i8 = st.host_k_i8;
    pack_ptr->host_v_i8 = st.host_v_i8;
    pack_ptr->host_k_scale = st.host_k_scale;
    pack_ptr->host_v_scale = st.host_v_scale;
    pack_ptr->dst_host_k_i8 = stage_host_k_i8_[ring];
    pack_ptr->dst_host_v_i8 = stage_host_v_i8_[ring];
    pack_ptr->dst_host_k_scale = stage_host_k_scale_[ring];
    pack_ptr->dst_host_v_scale = stage_host_v_scale_[ring];
    pack_ptr->dst_host_h = stage_host_h_[ring];
    pack_ptr->dst_host_slot = stage_host_dst_slot_[ring];
    pack_ptr->n_plan_tasks = n_plan_tasks;
    pack_ptr->n_h2d_tasks = n_h2d_tasks;
    pack_ptr->eff_cap = eff_cap;
    pack_ptr->H_kv = cfg_.n_head_kv;
    pack_ptr->M = cfg_.max_blocks();
    pack_ptr->W = cfg_.resident_blocks();
    pack_ptr->blk_elems = blk_elems;
    pack_ptr->blk_sc_elems = blk_sc_elems;
    NonUvaPackArgs* pack_args = tracker->add(std::move(pack_ptr));

    err = cudaLaunchHostFunc(bg_copy_stream_, non_uva_pack_host_fn, pack_args);
    if (err != cudaSuccess) {
        tracker->remove_unsubmitted(pack_args);
        return set_cuda_error(err, "cudaLaunchHostFunc(non_uva_pack)");
    }

    err = cudaMemcpyAsync(stage_gather_k_i8_[ring], stage_host_k_i8_[ring],
                          n_h2d * blk_elems * sizeof(int8_t), cudaMemcpyHostToDevice, bg_copy_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(gather_k_i8)");
    err = cudaMemcpyAsync(stage_gather_v_i8_[ring], stage_host_v_i8_[ring],
                          n_h2d * blk_elems * sizeof(int8_t), cudaMemcpyHostToDevice, bg_copy_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(gather_v_i8)");
    err = cudaMemcpyAsync(stage_gather_k_scale_[ring], stage_host_k_scale_[ring],
                          n_h2d * blk_sc_elems * sizeof(float), cudaMemcpyHostToDevice, bg_copy_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(gather_k_scale)");
    err = cudaMemcpyAsync(stage_gather_v_scale_[ring], stage_host_v_scale_[ring],
                          n_h2d * blk_sc_elems * sizeof(float), cudaMemcpyHostToDevice, bg_copy_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(gather_v_scale)");
    err = cudaMemcpyAsync(stage_gather_h_[ring], stage_host_h_[ring],
                          n_h2d * sizeof(int32_t), cudaMemcpyHostToDevice, bg_copy_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(gather_h)");
    err = cudaMemcpyAsync(stage_gather_dst_slot_[ring], stage_host_dst_slot_[ring],
                          n_h2d * sizeof(int32_t), cudaMemcpyHostToDevice, bg_copy_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(gather_dst_slot)");

    if (cfg_.kv_dtype == OasisGgmlDType::F16) {
        dispatch_staged_gather<__half>(
            cfg_, st, d_wht_signs_,
            stage_gather_k_i8_[ring], stage_gather_v_i8_[ring],
            stage_gather_k_scale_[ring], stage_gather_v_scale_[ring],
            stage_gather_h_[ring], stage_gather_dst_slot_[ring],
            n_h2d_tasks, bg_copy_stream_);
    } else {
        dispatch_staged_gather<oasis_bf16>(
            cfg_, st, d_wht_signs_,
            stage_gather_k_i8_[ring], stage_gather_v_i8_[ring],
            stage_gather_k_scale_[ring], stage_gather_v_scale_[ring],
            stage_gather_h_[ring], stage_gather_dst_slot_[ring],
            n_h2d_tasks, bg_copy_stream_);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "staged_gather_hot_slab_kernel");

    vs = refresh_mask(layer, bg_copy_stream_);
    if (vs != OasisGgmlStatus::OK) return vs;

    err = cudaEventRecord(stage_slot_done_event_[ring], bg_copy_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(stage_slot_done)");
    err = cudaEventRecord(st.ready_event, bg_copy_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(ready_event_non_uva)");
    st.lookahead_pending = true;
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::submit_lookahead(
    int32_t layer,
    const void* q_dev,
    cudaStream_t main_stream,
    int32_t cap_override
) {
    return submit_lookahead_impl(layer, q_dev, cfg_.kv_dtype, main_stream, cap_override);
}

OasisGgmlStatus OasisGgmlPool::submit_lookahead_f32(
    int32_t layer,
    const float* q_dev,
    cudaStream_t main_stream,
    int32_t cap_override
) {
    return submit_lookahead_impl(layer, q_dev, OasisGgmlDType::F32, main_stream, cap_override);
}

OasisGgmlStatus OasisGgmlPool::submit_lookahead_graph_impl(
    int32_t layer,
    const void* q_dev,
    OasisGgmlDType q_dtype,
    cudaStream_t main_stream,
    int32_t cap_override
) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (!use_uva_) {
        last_error_ = "submit_lookahead_graph: CUDA graph decode requires UVA (use_uva_ == true)";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (q_dev == nullptr) {
        last_error_ = "submit_lookahead_graph: null q_dev";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(submit_lookahead_graph)");

    auto& st = layers_[static_cast<size_t>(layer)];
    const int32_t eff_cap = (cap_override >= 0)
        ? std::min<int32_t>(cap_override, kMaxTransferCap)
        : cfg_.transfer_cap_c;

    // 1) Snapshot q_dev into per-layer q_staging AND increment *d_step atomically on main_stream
    const int32_t q_elems = cfg_.n_head_q * cfg_.head_dim;
    if (q_dtype == OasisGgmlDType::F32) {
        stage_q_and_inc_step_kernel<float><<<1, 256, 0, main_stream>>>(
            reinterpret_cast<float*>(st.q_staging),
            reinterpret_cast<const float*>(q_dev),
            q_elems,
            st.d_step
        );
    } else if (q_dtype == OasisGgmlDType::F16) {
        stage_q_and_inc_step_kernel<__half><<<1, 256, 0, main_stream>>>(
            reinterpret_cast<__half*>(st.q_staging),
            reinterpret_cast<const __half*>(q_dev),
            q_elems,
            st.d_step
        );
    } else {
        stage_q_and_inc_step_kernel<oasis_bf16><<<1, 256, 0, main_stream>>>(
            reinterpret_cast<oasis_bf16*>(st.q_staging),
            reinterpret_cast<const oasis_bf16*>(q_dev),
            q_elems,
            st.d_step
        );
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "stage_q_and_inc_step_kernel");
    st.device_state_dirty = true;

    // Static config check: if sparse slots or transfer cap are disabled, nothing to schedule on bg_stream
    if (cfg_.sparse_blocks <= 0 || eff_cap <= 0) {
        return OasisGgmlStatus::OK;
    }

    // 2) Fork bg_stream_ from main_stream inside the captured CUDA graph
    err = cudaEventRecord(st.q_ready_event, main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaEventRecord(q_ready_event, graph)");
    err = cudaStreamWaitEvent(bg_stream_, st.q_ready_event, 0);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamWaitEvent(bg_stream, graph)");
    bg_capture_stream_.store(reinterpret_cast<uintptr_t>(main_stream), std::memory_order_release);

    // 3) Dynamic Score (reads *d_seq_len on device)
    vs = score_layer_index_impl(layer, st.q_staging, q_dtype, shared_scores_scratch_, st.d_seq_len, bg_stream_);
    if (vs != OasisGgmlStatus::OK) return vs;

    // 4) Dynamic Radix Top-K + Delta Select + LRS Eviction + Rebind (reads *d_seq_len and *d_step)
    topk_delta_select_evict_rebind_kernel<<<static_cast<unsigned int>(cfg_.n_head_kv), 256, 0, bg_stream_>>>(
        shared_scores_scratch_,
        st.gpu_to_cpu,
        st.cpu_to_gpu,
        st.last_selected_step,
        st.src_cpu_blocks,
        st.dst_gpu_slots,
        st.admit_valid,
        st.topk_blocks,
        st.admitted_counter,
        cfg_.n_head_kv,
        cfg_.max_blocks(),
        cfg_.resident_blocks(),
        cfg_.block_size,
        cfg_.local_blocks,
        cfg_.sink_blocks,
        cfg_.local_slot_start(),
        cfg_.sink_blocks,
        0,
        st.d_seq_len,
        st.d_step,
        eff_cap,
        0,
        st.retrieval_head_mask,
        cfg_.successor_cofetch
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "topk_delta_select_evict_rebind_kernel(graph)");

    // 5) Zero-copy UVA pinned host KV -> GPU hot-slab gather (no-op per task when admit_valid == 0)
    if (cfg_.kv_dtype == OasisGgmlDType::F16) {
        dispatch_uva_gather<__half>(cfg_, st, d_wht_signs_, eff_cap, bg_stream_);
    } else {
        dispatch_uva_gather<oasis_bf16>(cfg_, st, d_wht_signs_, eff_cap, bg_stream_);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return set_cuda_error(err, "uva_gather_hot_slab_kernel(graph)");

    // 6) Dynamic GQA FP16 attention mask refresh (reads *d_seq_len on device)
    return refresh_mask_dynamic(layer, bg_stream_);
}

OasisGgmlStatus OasisGgmlPool::submit_lookahead_graph(
    int32_t layer,
    const void* q_dev,
    cudaStream_t main_stream,
    int32_t cap_override
) {
    return submit_lookahead_graph_impl(layer, q_dev, cfg_.kv_dtype, main_stream, cap_override);
}

OasisGgmlStatus OasisGgmlPool::submit_lookahead_graph_f32(
    int32_t layer,
    const float* q_dev,
    cudaStream_t main_stream,
    int32_t cap_override
) {
    return submit_lookahead_graph_impl(layer, q_dev, OasisGgmlDType::F32, main_stream, cap_override);
}

OasisGgmlStatus OasisGgmlPool::wait_layer_ready(int32_t layer, cudaStream_t main_stream) {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;

    auto& st = layers_[static_cast<size_t>(layer)];
    if (!st.lookahead_pending) return OasisGgmlStatus::OK;

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(wait_layer_ready)");

    cudaError_t err = cudaStreamWaitEvent(main_stream, st.ready_event, 0);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamWaitEvent(main_stream)");
    st.lookahead_pending = false;
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::sync_background() {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(sync_background)");

    cudaError_t err = cudaStreamSynchronize(bg_stream_);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(bg_stream)");
    if (bg_copy_stream_ != nullptr) {
        err = cudaStreamSynchronize(bg_copy_stream_);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(bg_copy_stream)");
    }
    if (non_uva_pack_tracker_ != nullptr) {
        static_cast<NonUvaPackTracker*>(non_uva_pack_tracker_)->clear_after_sync();
    }
    for (auto& st : layers_) {
        st.lookahead_pending = false;
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::get_hot_kv_ptrs(
    int32_t layer,
    OasisGgmlHotKvView* out_view
) const {
    OasisGgmlStatus vs = validate_layer(layer);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (out_view == nullptr) return OasisGgmlStatus::INVALID_ARGUMENT;

    const auto& st = layers_[static_cast<size_t>(layer)];
    const int64_t D = cfg_.head_dim;
    const int64_t kv_len = cfg_.hot_kv_len();
    const int64_t H_kv = cfg_.n_head_kv;
    const int64_t mask_heads = cfg_.mask_head_count();
    const int64_t mask_pad = cfg_.mask_n_q_pad;
    constexpr size_t kElemBytes = 2u;  // F16 or BF16

    out_view->k_data = st.hot_k;
    out_view->v_data = st.hot_v;
    out_view->mask_f16_data = st.attn_mask_f16;
    out_view->rel_pos_data = st.hot_rel_pos;
    out_view->logical_seq_len = st.seq_len;
    out_view->hot_kv_len = static_cast<int32_t>(kv_len);
    out_view->dtype = cfg_.kv_dtype;
    out_view->layout = cfg_.layout;

    // GGML logical dims for `ggml_flash_attn_ext`: ne = [D, W*B, H_kv, 1]
    out_view->ne[0] = D;
    out_view->ne[1] = kv_len;
    out_view->ne[2] = H_kv;
    out_view->ne[3] = 1;

    if (cfg_.layout == OasisGgmlLayout::GGML_HND) {
        // Contiguous [H_kv, W*B, D] row-major <=> ggml ne = [D, W*B, H_kv, 1]
        out_view->nb[0] = kElemBytes;
        out_view->nb[1] = static_cast<size_t>(D) * kElemBytes;
        out_view->nb[2] = static_cast<size_t>(kv_len * D) * kElemBytes;
        out_view->nb[3] = static_cast<size_t>(H_kv * kv_len * D) * kElemBytes;
    } else {
        // Token-major [W*B, H_kv, D] row-major permuted (0, 2, 1, 3) -> ggml ne = [D, W*B, H_kv, 1]
        out_view->nb[0] = kElemBytes;
        out_view->nb[1] = static_cast<size_t>(H_kv * D) * kElemBytes;
        out_view->nb[2] = static_cast<size_t>(D) * kElemBytes;
        out_view->nb[3] = static_cast<size_t>(kv_len * H_kv * D) * kElemBytes;
    }

    // GGML GQA mask dims: ne = [W*B, mask_n_q_pad, mask_heads, 1] (GGML_TYPE_F16)
    if (cfg_.enable_mask) {
        out_view->mask_ne[0] = kv_len;
        out_view->mask_ne[1] = mask_pad;
        out_view->mask_ne[2] = mask_heads;
        out_view->mask_ne[3] = 1;
        out_view->mask_nb[0] = sizeof(uint16_t);
        out_view->mask_nb[1] = static_cast<size_t>(kv_len) * sizeof(uint16_t);
        out_view->mask_nb[2] = static_cast<size_t>(mask_pad * kv_len) * sizeof(uint16_t);
        out_view->mask_nb[3] = static_cast<size_t>(mask_heads * mask_pad * kv_len) * sizeof(uint16_t);
    } else {
        for (int i = 0; i < 4; ++i) {
            out_view->mask_ne[i] = 0;
            out_view->mask_nb[i] = 0;
        }
    }

    // Optional GGML indexed relative-position dims: ne = [W*B, 1, 1, 1] (GGML_TYPE_I32)
    if (cfg_.n_relative_extent > 0 && st.hot_rel_pos != nullptr) {
        out_view->rel_pos_ne[0] = kv_len;
        out_view->rel_pos_ne[1] = 1;
        out_view->rel_pos_ne[2] = 1;
        out_view->rel_pos_ne[3] = 1;
        out_view->rel_pos_nb[0] = sizeof(int32_t);
        out_view->rel_pos_nb[1] = static_cast<size_t>(kv_len) * sizeof(int32_t);
        out_view->rel_pos_nb[2] = static_cast<size_t>(kv_len) * sizeof(int32_t);
        out_view->rel_pos_nb[3] = static_cast<size_t>(kv_len) * sizeof(int32_t);
    } else {
        for (int i = 0; i < 4; ++i) {
            out_view->rel_pos_ne[i] = 0;
            out_view->rel_pos_nb[i] = 0;
        }
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlPool::copy_from(
    OasisGgmlPool& src,
    int32_t max_copy_len,
    cudaStream_t main_stream
) {
    if (!initialized_ || !src.initialized_) {
        last_error_ = "copy_from: pool not initialized";
        return OasisGgmlStatus::NOT_INITIALIZED;
    }
    if (&src == this) {
        if (max_copy_len >= 0) {
            return truncate_all(max_copy_len, main_stream);
        }
        return OasisGgmlStatus::OK;
    }
    const auto& scfg = src.cfg_;
    if (cfg_.n_full_layers != scfg.n_full_layers ||
        cfg_.n_head_q != scfg.n_head_q ||
        cfg_.n_head_kv != scfg.n_head_kv ||
        cfg_.head_dim != scfg.head_dim ||
        cfg_.block_size != scfg.block_size ||
        cfg_.sink_blocks != scfg.sink_blocks ||
        cfg_.sparse_blocks != scfg.sparse_blocks ||
        cfg_.local_blocks != scfg.local_blocks ||
        cfg_.max_seq_len != scfg.max_seq_len ||
        cfg_.index_mode != scfg.index_mode ||
        cfg_.host_quant != scfg.host_quant ||
        cfg_.kv_dtype != scfg.kv_dtype ||
        cfg_.layout != scfg.layout ||
        cfg_.enable_mask != scfg.enable_mask ||
        cfg_.mask_n_q_pad != scfg.mask_n_q_pad ||
        cfg_.n_relative_extent != scfg.n_relative_extent ||
        cfg_.rope_dim != scfg.rope_dim ||
        cfg_.wht_seed != scfg.wht_seed ||
        cfg_.has_per_head_mask() != scfg.has_per_head_mask() ||
        cfg_.layer_retrieval_head_masks != scfg.layer_retrieval_head_masks ||
        cfg_.local_only_window != scfg.local_only_window ||
        cfg_.device_id != scfg.device_id ||
        cfg_.layer_kv_source != scfg.layer_kv_source) {
        last_error_ = "copy_from: incompatible OasisGgmlConfig between source and destination pools";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(copy_from)");

    // Drain background lookahead and host scalar mirrors on both pools before cloning.
    OasisGgmlStatus st = src.sync_background();
    if (st != OasisGgmlStatus::OK) {
        last_error_ = "copy_from(src.sync_background): " + src.last_error();
        return st;
    }
    st = src.sync_host_state(main_stream);
    if (st != OasisGgmlStatus::OK) {
        last_error_ = "copy_from(src.sync_host_state): " + src.last_error();
        return st;
    }
    st = sync_background();
    if (st != OasisGgmlStatus::OK) return st;
    st = sync_host_state(main_stream);
    if (st != OasisGgmlStatus::OK) return st;

    // Ensure all prior GPU UVA writes to src's pinned host tier are visible on CPU.
    cudaError_t err = (main_stream == nullptr) ? cudaDeviceSynchronize() : cudaStreamSynchronize(main_stream);
    if (err != cudaSuccess) return set_cuda_error(err, "cudaStreamSynchronize(copy_from_pre)");

    if (max_copy_len == 0) {
        return reset_all(main_stream);
    }

    const int64_t H_kv = cfg_.n_head_kv;
    const int64_t D = cfg_.head_dim;
    const int64_t B = cfg_.block_size;
    const int64_t W = cfg_.resident_blocks();
    const int64_t M = cfg_.max_blocks();
    const int64_t HK_DIM = cfg_.host_kv_dim();
    const bool is_sphere = (cfg_.index_mode == OasisIndexMode::SPHERE_INT4);
    const size_t hot_bytes = static_cast<size_t>(cfg_.hot_slab_bytes());
    const size_t mask_bytes = static_cast<size_t>(cfg_.mask_head_count() * cfg_.mask_n_q_pad * W * B) * sizeof(uint16_t);
    const size_t rel_pos_bytes = static_cast<size_t>(W * B) * sizeof(int32_t);
    const size_t tail_bytes = static_cast<size_t>(H_kv * D) * sizeof(float);

    bool need_truncate = false;
    for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
        const auto& src_st = src.layers_[static_cast<size_t>(l)];
        auto& dst_st = layers_[static_cast<size_t>(l)];

        if (src_st.seq_len <= 0) {
            st = reset_layer(l, main_stream);
            if (st != OasisGgmlStatus::OK) return st;
            continue;
        }
        if (max_copy_len > 0 && max_copy_len < src_st.seq_len) {
            need_truncate = true;
        }

        // Copy owner layer host KV + GPU index only for populated flushed blocks [0 .. fb).
        if (dst_st.kv_source_layer == l) {
            const int32_t fb = std::max<int32_t>(0, std::min<int32_t>(src_st.flushed_blks, static_cast<int32_t>(M)));
            if (fb > 0) {
                const size_t head_kv_stride = static_cast<size_t>(M * B * HK_DIM);
                const size_t copy_kv_bytes = static_cast<size_t>(fb) * static_cast<size_t>(B * HK_DIM);
                const size_t head_sc_stride = static_cast<size_t>(M * B);
                const size_t copy_sc_bytes = static_cast<size_t>(fb) * static_cast<size_t>(B) * sizeof(float);
                for (int64_t h = 0; h < H_kv; ++h) {
                    const size_t kv_off = static_cast<size_t>(h) * head_kv_stride;
                    const size_t sc_off = static_cast<size_t>(h) * head_sc_stride;
                    std::memcpy(dst_st.host_k_i8 + kv_off, src_st.host_k_i8 + kv_off, copy_kv_bytes);
                    std::memcpy(dst_st.host_v_i8 + kv_off, src_st.host_v_i8 + kv_off, copy_kv_bytes);
                    std::memcpy(dst_st.host_k_scale + sc_off, src_st.host_k_scale + sc_off, copy_sc_bytes);
                    std::memcpy(dst_st.host_v_scale + sc_off, src_st.host_v_scale + sc_off, copy_sc_bytes);

                    if (is_sphere) {
                        const size_t sp_stride = static_cast<size_t>(M * (D / 2));
                        const size_t sp_copy = static_cast<size_t>(fb) * static_cast<size_t>(D / 2);
                        const size_t sc_idx_stride = static_cast<size_t>(M);
                        const size_t sc_idx_copy = static_cast<size_t>(fb) * sizeof(float);
                        const size_t rad_stride = static_cast<size_t>(M * 2) * sizeof(uint16_t);
                        const size_t rad_copy = static_cast<size_t>(fb * 2) * sizeof(uint16_t);
                        err = cudaMemcpyAsync(
                            dst_st.sphere_packed + static_cast<size_t>(h) * sp_stride,
                            src_st.sphere_packed + static_cast<size_t>(h) * sp_stride,
                            sp_copy, cudaMemcpyDeviceToDevice, main_stream);
                        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_sphere_packed)");
                        err = cudaMemcpyAsync(
                            dst_st.sphere_scale + static_cast<size_t>(h) * sc_idx_stride,
                            src_st.sphere_scale + static_cast<size_t>(h) * sc_idx_stride,
                            sc_idx_copy, cudaMemcpyDeviceToDevice, main_stream);
                        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_sphere_scale)");
                        err = cudaMemcpyAsync(
                            static_cast<uint8_t*>(dst_st.sphere_radii) + static_cast<size_t>(h) * rad_stride,
                            static_cast<const uint8_t*>(src_st.sphere_radii) + static_cast<size_t>(h) * rad_stride,
                            rad_copy, cudaMemcpyDeviceToDevice, main_stream);
                        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_sphere_radii)");
                    } else {
                        const size_t idx_stride = static_cast<size_t>(M * D);
                        const size_t idx_copy = static_cast<size_t>(fb) * static_cast<size_t>(D);
                        const size_t sc_idx_stride = static_cast<size_t>(M);
                        const size_t sc_idx_copy = static_cast<size_t>(fb) * sizeof(float);
                        err = cudaMemcpyAsync(
                            dst_st.idx_k_min + static_cast<size_t>(h) * idx_stride,
                            src_st.idx_k_min + static_cast<size_t>(h) * idx_stride,
                            idx_copy, cudaMemcpyDeviceToDevice, main_stream);
                        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_idx_k_min)");
                        err = cudaMemcpyAsync(
                            dst_st.idx_k_max + static_cast<size_t>(h) * idx_stride,
                            src_st.idx_k_max + static_cast<size_t>(h) * idx_stride,
                            idx_copy, cudaMemcpyDeviceToDevice, main_stream);
                        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_idx_k_max)");
                        err = cudaMemcpyAsync(
                            dst_st.idx_k_min_scale + static_cast<size_t>(h) * sc_idx_stride,
                            src_st.idx_k_min_scale + static_cast<size_t>(h) * sc_idx_stride,
                            sc_idx_copy, cudaMemcpyDeviceToDevice, main_stream);
                        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_idx_k_min_scale)");
                        err = cudaMemcpyAsync(
                            dst_st.idx_k_max_scale + static_cast<size_t>(h) * sc_idx_stride,
                            src_st.idx_k_max_scale + static_cast<size_t>(h) * sc_idx_stride,
                            sc_idx_copy, cudaMemcpyDeviceToDevice, main_stream);
                        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_idx_k_max_scale)");
                    }
                }
            }
            if (!is_sphere) {
                err = cudaMemcpyAsync(dst_st.tail_k_min, src_st.tail_k_min, tail_bytes, cudaMemcpyDeviceToDevice, main_stream);
                if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_tail_k_min)");
                err = cudaMemcpyAsync(dst_st.tail_k_max, src_st.tail_k_max, tail_bytes, cudaMemcpyDeviceToDevice, main_stream);
                if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_tail_k_max)");
            }
        }

        // Copy hot slabs, masks, page tables, and device scalars for all layers (owner and shared).
        err = cudaMemcpyAsync(dst_st.hot_k, src_st.hot_k, hot_bytes, cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_hot_k)");
        err = cudaMemcpyAsync(dst_st.hot_v, src_st.hot_v, hot_bytes, cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_hot_v)");
        if (cfg_.enable_mask && dst_st.attn_mask_f16 != nullptr && src_st.attn_mask_f16 != nullptr) {
            err = cudaMemcpyAsync(dst_st.attn_mask_f16, src_st.attn_mask_f16, mask_bytes, cudaMemcpyDeviceToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_mask)");
        }
        if (cfg_.n_relative_extent > 0 && dst_st.hot_rel_pos != nullptr && src_st.hot_rel_pos != nullptr) {
            err = cudaMemcpyAsync(dst_st.hot_rel_pos, src_st.hot_rel_pos, rel_pos_bytes, cudaMemcpyDeviceToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_rel_pos)");
        }
        err = cudaMemcpyAsync(dst_st.gpu_to_cpu, src_st.gpu_to_cpu, static_cast<size_t>(H_kv * W) * sizeof(int32_t), cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_gpu_to_cpu)");
        err = cudaMemcpyAsync(dst_st.cpu_to_gpu, src_st.cpu_to_gpu, static_cast<size_t>(H_kv * M) * sizeof(int32_t), cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_cpu_to_gpu)");
        err = cudaMemcpyAsync(dst_st.last_selected_step, src_st.last_selected_step, static_cast<size_t>(H_kv * W) * sizeof(int64_t), cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_lrs)");
        err = cudaMemcpyAsync(dst_st.d_seq_len, src_st.d_seq_len, sizeof(int32_t), cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_d_seq_len)");
        err = cudaMemcpyAsync(dst_st.d_step, src_st.d_step, sizeof(int64_t), cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_d_step)");
        err = cudaMemcpyAsync(dst_st.admitted_counter, src_st.admitted_counter, sizeof(uint64_t), cudaMemcpyDeviceToDevice, main_stream);
        if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(copy_admitted_counter)");

        dst_st.seq_len = src_st.seq_len;
        dst_st.flushed_blks = src_st.flushed_blks;
        dst_st.step = src_st.step;
        dst_st.retrieval_head_mask = src_st.retrieval_head_mask;
        dst_st.lookahead_pending = false;
        dst_st.device_state_dirty = false;
    }

    if (need_truncate) {
        st = truncate_all(max_copy_len, main_stream);
        if (st != OasisGgmlStatus::OK) return st;
    } else if (main_stream == nullptr) {
        err = cudaDeviceSynchronize();
        if (err != cudaSuccess) return set_cuda_error(err, "cudaDeviceSynchronize(copy_from_post)");
    }
    return OasisGgmlStatus::OK;
}

// ============================================================================
// OasisGgmlMultiSlotPool Implementation
// ============================================================================

OasisGgmlMultiSlotPool::OasisGgmlMultiSlotPool() = default;

OasisGgmlMultiSlotPool::~OasisGgmlMultiSlotPool() {
    destroy();
}

OasisGgmlStatus OasisGgmlMultiSlotPool::set_cuda_error(int cuda_err, const char* context) {
    last_error_ = std::string(context) + ": " +
                  cudaGetErrorString(static_cast<cudaError_t>(cuda_err));
    return OasisGgmlStatus::CUDA_ERROR;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::validate_slot(int32_t slot_id) const {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (slot_id < 0 || slot_id >= n_slots_) return OasisGgmlStatus::OUT_OF_RANGE;
    return OasisGgmlStatus::OK;
}

size_t OasisGgmlMultiSlotPool::hot_slab_slice_bytes() const noexcept {
    return static_cast<size_t>(cfg_.hot_slab_bytes());
}

size_t OasisGgmlMultiSlotPool::mask_slice_bytes() const noexcept {
    if (!cfg_.enable_mask) return 0u;
    const size_t mask_heads = static_cast<size_t>(std::max<int32_t>(1, cfg_.mask_head_count()));
    const size_t mask_pad = static_cast<size_t>(std::max<int32_t>(1, cfg_.mask_n_q_pad));
    return mask_heads * mask_pad * static_cast<size_t>(cfg_.hot_kv_len()) * sizeof(uint16_t);
}

size_t OasisGgmlMultiSlotPool::rel_pos_slice_bytes() const noexcept {
    if (cfg_.n_relative_extent <= 0) return 0u;
    return static_cast<size_t>(cfg_.hot_kv_len()) * sizeof(int32_t);
}

OasisGgmlMemoryFootprint OasisGgmlMultiSlotPool::estimate_memory_footprint(
    const OasisGgmlConfig& cfg,
    int32_t n_slots
) noexcept {
    const size_t ns = static_cast<size_t>(std::max<int32_t>(1, n_slots));
    OasisGgmlMemoryFootprint fp = OasisGgmlPool::estimate_memory_footprint(cfg);
    fp.gpu_hot_kv_bytes *= ns;
    fp.gpu_index_bytes *= ns;
    fp.gpu_metadata_bytes *= ns;
    if (ns > 1u) {
        // Account for the lazily allocated 1-layer decode gather scratch (used for non-contiguous slot batches)
        const size_t hot_slice = static_cast<size_t>(std::max<int64_t>(0, cfg.hot_slab_bytes()));
        const size_t mask_heads = static_cast<size_t>(std::max<int32_t>(1, cfg.mask_head_count()));
        const size_t mask_pad = static_cast<size_t>(std::max<int32_t>(1, cfg.mask_n_q_pad));
        const size_t hot_len = static_cast<size_t>(std::max<int32_t>(0, cfg.hot_kv_len()));
        const size_t mask_slice = cfg.enable_mask ? (mask_heads * mask_pad * hot_len * sizeof(uint16_t)) : 0u;
        const size_t rel_slice = (cfg.n_relative_extent > 0) ? (hot_len * sizeof(int32_t)) : 0u;
        fp.gpu_metadata_bytes += ns * (2u * hot_slice + mask_slice + rel_slice);
    }
    fp.gpu_total_bytes = fp.gpu_hot_kv_bytes + fp.gpu_index_bytes + fp.gpu_metadata_bytes;
    fp.host_pinned_kv_bytes *= ns;
    return fp;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::init(const OasisGgmlConfig& cfg, int32_t n_slots) {
    destroy();
    last_error_.clear();

    if (n_slots < 1 || n_slots > kMaxSlots) {
        last_error_ = "OasisGgmlMultiSlotPool::init: n_slots must be in [1, 256]";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (!validate_config(cfg, last_error_)) {
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (!cfg.external_hot_k.empty() || !cfg.external_hot_v.empty() ||
        !cfg.external_attn_mask_f16.empty() || !cfg.external_hot_rel_pos.empty()) {
        last_error_ = "OasisGgmlMultiSlotPool::init: external_hot_* must be empty";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    cfg_ = cfg;
    if (cfg_.rope_dim < 0) {
        cfg_.rope_dim = cfg_.head_dim;
    }
    n_slots_ = n_slots;
    slots_.resize(static_cast<size_t>(n_slots_));
    layer_has_aliases_.assign(static_cast<size_t>(cfg_.n_full_layers), false);
    for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
        const int32_t src = cfg_.kv_source_layer(l);
        if (src != l && src >= 0 && src < cfg_.n_full_layers) {
            layer_has_aliases_[static_cast<size_t>(src)] = true;
        }
    }

    if (n_slots_ == 1) {
        auto p0 = std::make_unique<OasisGgmlPool>();
        const OasisGgmlStatus st = p0->init(cfg_);
        if (st != OasisGgmlStatus::OK) {
            last_error_ = p0->last_error();
            destroy();
            return st;
        }
        slots_[0] = std::move(p0);
        initialized_ = true;
        return OasisGgmlStatus::OK;
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(MultiSlotPool::init)");

    const int32_t L = cfg_.n_full_layers;
    const size_t ns = static_cast<size_t>(n_slots_);
    const size_t kv_slice = hot_slab_slice_bytes();
    const size_t mask_slice = mask_slice_bytes();
    const size_t rel_slice = rel_pos_slice_bytes();

    stacked_hot_k_.assign(static_cast<size_t>(L), nullptr);
    stacked_hot_v_.assign(static_cast<size_t>(L), nullptr);
    if (cfg_.enable_mask) {
        stacked_mask_.assign(static_cast<size_t>(L), nullptr);
    }
    if (cfg_.n_relative_extent > 0) {
        stacked_rel_pos_.assign(static_cast<size_t>(L), nullptr);
    }

    auto alloc_zero = [&](void** ptr, size_t bytes, const char* name) -> bool {
        cudaError_t e = cudaMalloc(ptr, bytes);
        if (e != cudaSuccess) {
            set_cuda_error(e, name);
            return false;
        }
        e = cudaMemset(*ptr, 0, bytes);
        if (e != cudaSuccess) {
            set_cuda_error(e, name);
            return false;
        }
        return true;
    };

    for (int32_t l = 0; l < L; ++l) {
        const size_t idx = static_cast<size_t>(l);
        if (!alloc_zero(&stacked_hot_k_[idx], ns * kv_slice, "cudaMalloc(stacked_hot_k)") ||
            !alloc_zero(&stacked_hot_v_[idx], ns * kv_slice, "cudaMalloc(stacked_hot_v)") ||
            (cfg_.enable_mask && !alloc_zero(&stacked_mask_[idx], ns * mask_slice, "cudaMalloc(stacked_mask)")) ||
            (cfg_.n_relative_extent > 0 && !alloc_zero(reinterpret_cast<void**>(&stacked_rel_pos_[idx]), ns * rel_slice, "cudaMalloc(stacked_rel_pos)"))) {
            destroy();
            return OasisGgmlStatus::CUDA_ERROR;
        }
    }

    // Initialize slot 0 eagerly so UVA detection and config sanity happen up front.
    initialized_ = true;
    const OasisGgmlStatus st0 = ensure_slot(0);
    if (st0 != OasisGgmlStatus::OK) {
        destroy();
        return st0;
    }
    return OasisGgmlStatus::OK;
}

void OasisGgmlMultiSlotPool::destroy() {
    // Destroy child pools FIRST while stacked buffers are still valid (children do not free them).
    for (auto& sp : slots_) {
        if (sp) {
            sp->destroy();
            sp.reset();
        }
    }
    slots_.clear();

    if (!stacked_hot_k_.empty() || !stacked_hot_v_.empty() || !stacked_mask_.empty() ||
        !stacked_rel_pos_.empty() || decode_gather_k_ != nullptr || decode_gather_v_ != nullptr ||
        decode_gather_mask_ != nullptr || decode_gather_rel_pos_ != nullptr ||
        verify_k_ != nullptr || verify_v_ != nullptr || verify_mask_ != nullptr ||
        verify_rel_pos_ != nullptr || !verify_owner_k_.empty() || !verify_owner_v_.empty()) {
        ScopedCudaDevice dev_guard(cfg_.device_id);
        for (void* p : stacked_hot_k_) { if (p) (void) cudaFree(p); }
        for (void* p : stacked_hot_v_) { if (p) (void) cudaFree(p); }
        for (void* p : stacked_mask_) { if (p) (void) cudaFree(p); }
        for (int32_t* p : stacked_rel_pos_) { if (p) (void) cudaFree(p); }
        if (decode_gather_k_) (void) cudaFree(decode_gather_k_);
        if (decode_gather_v_) (void) cudaFree(decode_gather_v_);
        if (decode_gather_mask_) (void) cudaFree(decode_gather_mask_);
        if (decode_gather_rel_pos_) (void) cudaFree(decode_gather_rel_pos_);
        if (verify_k_) (void) cudaFree(verify_k_);
        if (verify_v_) (void) cudaFree(verify_v_);
        if (verify_mask_) (void) cudaFree(verify_mask_);
        if (verify_rel_pos_) (void) cudaFree(verify_rel_pos_);
        for (void* p : verify_owner_k_) { if (p) (void) cudaFree(p); }
        for (void* p : verify_owner_v_) { if (p) (void) cudaFree(p); }
    }
    stacked_hot_k_.clear();
    stacked_hot_v_.clear();
    stacked_mask_.clear();
    stacked_rel_pos_.clear();
    decode_gather_k_ = nullptr;
    decode_gather_v_ = nullptr;
    decode_gather_mask_ = nullptr;
    decode_gather_rel_pos_ = nullptr;
    verify_k_ = nullptr;
    verify_v_ = nullptr;
    verify_mask_ = nullptr;
    verify_rel_pos_ = nullptr;
    verify_kv_bytes_ = 0;
    verify_mask_bytes_ = 0;
    verify_rel_pos_bytes_ = 0;
    verify_cap_kv_len_ = 0;
    verify_cap_k_ = 0;
    verify_cap_slots_ = 0;
    verify_owner_k_.clear();
    verify_owner_v_.clear();
    layer_has_aliases_.clear();
    n_slots_ = 0;
    initialized_ = false;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::ensure_slot(int32_t slot_id) {
    const OasisGgmlStatus vs = validate_slot(slot_id);
    if (vs != OasisGgmlStatus::OK) return vs;
    if (slots_[static_cast<size_t>(slot_id)] != nullptr) {
        return OasisGgmlStatus::OK;
    }

    OasisGgmlConfig scfg = cfg_;
    const int32_t L = cfg_.n_full_layers;
    const size_t s_idx = static_cast<size_t>(slot_id);
    const size_t kv_slice = hot_slab_slice_bytes();
    const size_t mask_slice = mask_slice_bytes();
    const size_t rel_slice = rel_pos_slice_bytes();

    scfg.external_hot_k.resize(static_cast<size_t>(L));
    scfg.external_hot_v.resize(static_cast<size_t>(L));
    if (cfg_.enable_mask) {
        scfg.external_attn_mask_f16.resize(static_cast<size_t>(L));
    }
    if (cfg_.n_relative_extent > 0) {
        scfg.external_hot_rel_pos.resize(static_cast<size_t>(L));
    }
    for (int32_t l = 0; l < L; ++l) {
        const size_t li = static_cast<size_t>(l);
        scfg.external_hot_k[li] = static_cast<uint8_t*>(stacked_hot_k_[li]) + s_idx * kv_slice;
        scfg.external_hot_v[li] = static_cast<uint8_t*>(stacked_hot_v_[li]) + s_idx * kv_slice;
        if (cfg_.enable_mask) {
            scfg.external_attn_mask_f16[li] = static_cast<uint8_t*>(stacked_mask_[li]) + s_idx * mask_slice;
        }
        if (cfg_.n_relative_extent > 0) {
            scfg.external_hot_rel_pos[li] = reinterpret_cast<int32_t*>(
                reinterpret_cast<uint8_t*>(stacked_rel_pos_[li]) + s_idx * rel_slice);
        }
    }

    auto sp = std::make_unique<OasisGgmlPool>();
    const OasisGgmlStatus st = sp->init(scfg);
    if (st != OasisGgmlStatus::OK) {
        last_error_ = "ensure_slot(" + std::to_string(slot_id) + "): " + sp->last_error();
        return st;
    }
    slots_[s_idx] = std::move(sp);
    return OasisGgmlStatus::OK;
}

bool OasisGgmlMultiSlotPool::is_slot_allocated(int32_t slot_id) const noexcept {
    return initialized_ && slot_id >= 0 && slot_id < n_slots_ && slots_[static_cast<size_t>(slot_id)] != nullptr;
}

int32_t OasisGgmlMultiSlotPool::allocated_slot_count() const noexcept {
    int32_t cnt = 0;
    for (const auto& sp : slots_) {
        if (sp != nullptr) ++cnt;
    }
    return cnt;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::reset_all(cudaStream_t main_stream) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    for (int32_t s = 0; s < n_slots_; ++s) {
        if (slots_[static_cast<size_t>(s)] != nullptr) {
            const OasisGgmlStatus st = slots_[static_cast<size_t>(s)]->reset_all(main_stream);
            if (st != OasisGgmlStatus::OK) {
                last_error_ = slots_[static_cast<size_t>(s)]->last_error();
                return st;
            }
        }
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::reset_slot(int32_t slot_id, cudaStream_t main_stream) {
    const OasisGgmlStatus vs = validate_slot(slot_id);
    if (vs != OasisGgmlStatus::OK) return vs;
    auto* sp = slots_[static_cast<size_t>(slot_id)].get();
    if (!sp) return OasisGgmlStatus::OK;
    const OasisGgmlStatus st = sp->reset_all(main_stream);
    if (st != OasisGgmlStatus::OK) last_error_ = sp->last_error();
    return st;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::truncate_slot(
    int32_t slot_id,
    int32_t new_seq_len,
    cudaStream_t main_stream
) {
    const OasisGgmlStatus vs = validate_slot(slot_id);
    if (vs != OasisGgmlStatus::OK) return vs;
    auto* sp = slots_[static_cast<size_t>(slot_id)].get();
    if (!sp) return OasisGgmlStatus::OK;
    const OasisGgmlStatus st = sp->truncate_all(new_seq_len, main_stream);
    if (st != OasisGgmlStatus::OK) last_error_ = sp->last_error();
    return st;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::copy_slot(
    int32_t src_slot,
    int32_t dst_slot,
    int32_t max_copy_len,
    cudaStream_t main_stream
) {
    OasisGgmlStatus vs = validate_slot(src_slot);
    if (vs != OasisGgmlStatus::OK) return vs;
    vs = validate_slot(dst_slot);
    if (vs != OasisGgmlStatus::OK) return vs;

    if (src_slot == dst_slot) {
        if (max_copy_len >= 0 && slots_[static_cast<size_t>(src_slot)] != nullptr) {
            return truncate_slot(src_slot, max_copy_len, main_stream);
        }
        return OasisGgmlStatus::OK;
    }

    auto* src = slots_[static_cast<size_t>(src_slot)].get();
    if (!src || max_copy_len == 0) {
        return reset_slot(dst_slot, main_stream);
    }

    const OasisGgmlStatus es = ensure_slot(dst_slot);
    if (es != OasisGgmlStatus::OK) return es;

    auto* dst = slots_[static_cast<size_t>(dst_slot)].get();
    const OasisGgmlStatus st = dst->copy_from(*src, max_copy_len, main_stream);
    if (st != OasisGgmlStatus::OK) last_error_ = dst->last_error();
    return st;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::export_slot_state_size(
    int32_t slot_id,
    size_t* out_size,
    cudaStream_t main_stream
) {
    const OasisGgmlStatus es = ensure_slot(slot_id);
    if (es != OasisGgmlStatus::OK) return es;
    auto* sp = slots_[static_cast<size_t>(slot_id)].get();
    const OasisGgmlStatus st = sp->export_state_size(out_size, main_stream);
    if (st != OasisGgmlStatus::OK) last_error_ = sp->last_error();
    return st;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::export_slot_state_into(
    int32_t slot_id,
    uint8_t* out_buf,
    size_t out_cap,
    size_t* out_written,
    cudaStream_t main_stream
) {
    const OasisGgmlStatus es = ensure_slot(slot_id);
    if (es != OasisGgmlStatus::OK) return es;
    auto* sp = slots_[static_cast<size_t>(slot_id)].get();
    const OasisGgmlStatus st = sp->export_state_into(out_buf, out_cap, out_written, main_stream);
    if (st != OasisGgmlStatus::OK) last_error_ = sp->last_error();
    return st;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::export_slot_state(
    int32_t slot_id,
    std::vector<uint8_t>& out_bytes,
    cudaStream_t main_stream
) {
    const OasisGgmlStatus es = ensure_slot(slot_id);
    if (es != OasisGgmlStatus::OK) return es;
    auto* sp = slots_[static_cast<size_t>(slot_id)].get();
    const OasisGgmlStatus st = sp->export_state(out_bytes, main_stream);
    if (st != OasisGgmlStatus::OK) last_error_ = sp->last_error();
    return st;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::import_slot_state(
    int32_t slot_id,
    const uint8_t* data,
    size_t size,
    cudaStream_t main_stream
) {
    const OasisGgmlStatus es = ensure_slot(slot_id);
    if (es != OasisGgmlStatus::OK) return es;
    auto* sp = slots_[static_cast<size_t>(slot_id)].get();
    const OasisGgmlStatus st = sp->import_state(data, size, main_stream);
    if (st != OasisGgmlStatus::OK) last_error_ = sp->last_error();
    return st;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::ensure_prefill_scratch(
    int32_t min_tokens,
    void** out_k,
    void** out_v,
    int32_t* out_cap_tokens
) {
    if (!initialized_ || !slots_[0]) return OasisGgmlStatus::NOT_INITIALIZED;
    const OasisGgmlStatus st = slots_[0]->ensure_prefill_scratch(min_tokens, out_k, out_v, out_cap_tokens);
    if (st != OasisGgmlStatus::OK) last_error_ = slots_[0]->last_error();
    return st;
}

void OasisGgmlMultiSlotPool::release_prefill_scratch(cudaStream_t stream) {
    if (initialized_ && slots_[0]) {
        slots_[0]->release_prefill_scratch(stream);
    }
}

bool OasisGgmlMultiSlotPool::has_prefill_scratch() const noexcept {
    return initialized_ && slots_[0] && slots_[0]->has_prefill_scratch();
}

OasisGgmlStatus OasisGgmlMultiSlotPool::ensure_decode_gather(
    void** out_k,
    void** out_v,
    void** out_mask,
    int32_t** out_rel_pos,
    size_t* out_kv_bytes,
    size_t* out_mask_bytes,
    size_t* out_rel_pos_bytes
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    const size_t ns = static_cast<size_t>(n_slots_);
    const size_t kv_bytes = ns * hot_slab_slice_bytes();
    const size_t mask_bytes = ns * mask_slice_bytes();
    const size_t rel_bytes = ns * rel_pos_slice_bytes();

    if (decode_gather_k_ == nullptr) {
        ScopedCudaDevice dev_guard(cfg_.device_id);
        if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(ensure_decode_gather)");

        auto alloc_g = [&](void** ptr, size_t bytes, const char* name) -> bool {
            cudaError_t e = cudaMalloc(ptr, bytes);
            if (e != cudaSuccess) {
                set_cuda_error(e, name);
                return false;
            }
            return true;
        };
        if (!alloc_g(&decode_gather_k_, kv_bytes, "cudaMalloc(decode_gather_k)") ||
            !alloc_g(&decode_gather_v_, kv_bytes, "cudaMalloc(decode_gather_v)") ||
            (cfg_.enable_mask && !alloc_g(&decode_gather_mask_, mask_bytes, "cudaMalloc(decode_gather_mask)")) ||
            (cfg_.n_relative_extent > 0 && !alloc_g(reinterpret_cast<void**>(&decode_gather_rel_pos_), rel_bytes, "cudaMalloc(decode_gather_rel_pos)"))) {
            if (decode_gather_k_) { (void) cudaFree(decode_gather_k_); decode_gather_k_ = nullptr; }
            if (decode_gather_v_) { (void) cudaFree(decode_gather_v_); decode_gather_v_ = nullptr; }
            if (decode_gather_mask_) { (void) cudaFree(decode_gather_mask_); decode_gather_mask_ = nullptr; }
            if (decode_gather_rel_pos_) { (void) cudaFree(decode_gather_rel_pos_); decode_gather_rel_pos_ = nullptr; }
            return OasisGgmlStatus::CUDA_ERROR;
        }
    }

    if (out_k) *out_k = decode_gather_k_;
    if (out_v) *out_v = decode_gather_v_;
    if (out_mask) *out_mask = decode_gather_mask_;
    if (out_rel_pos) *out_rel_pos = decode_gather_rel_pos_;
    if (out_kv_bytes) *out_kv_bytes = kv_bytes;
    if (out_mask_bytes) *out_mask_bytes = mask_bytes;
    if (out_rel_pos_bytes) *out_rel_pos_bytes = rel_bytes;
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::prefill_materialize_slot_f32(
    int32_t slot_id,
    int32_t layer,
    const float* k_cur_dev,
    const float* v_cur_dev,
    int32_t start_pos,
    int32_t n_tokens,
    int32_t total_kv_len,
    OasisGgmlLayout input_layout,
    void* dst_k_dev,
    void* dst_v_dev,
    cudaStream_t main_stream
) {
    const OasisGgmlStatus es = ensure_slot(slot_id);
    if (es != OasisGgmlStatus::OK) return es;
    auto* sp = slots_[static_cast<size_t>(slot_id)].get();
    const OasisGgmlStatus st = sp->prefill_materialize_layer_f32(
        layer, k_cur_dev, v_cur_dev, start_pos, n_tokens, total_kv_len,
        input_layout, dst_k_dev, dst_v_dev, main_stream);
    if (st != OasisGgmlStatus::OK) last_error_ = sp->last_error();
    return st;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::append_prefill_chunk_slot_f32(
    int32_t slot_id,
    int32_t layer,
    const float* k_dev,
    const float* v_dev,
    int32_t start_pos,
    int32_t n_tokens,
    OasisGgmlLayout input_layout,
    cudaStream_t main_stream
) {
    const OasisGgmlStatus es = ensure_slot(slot_id);
    if (es != OasisGgmlStatus::OK) return es;
    auto* sp = slots_[static_cast<size_t>(slot_id)].get();
    const OasisGgmlStatus st = sp->append_prefill_chunk_f32(
        layer, k_dev, v_dev, start_pos, n_tokens, input_layout, main_stream);
    if (st != OasisGgmlStatus::OK) last_error_ = sp->last_error();
    return st;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::submit_lookahead_slot_f32(
    int32_t slot_id,
    int32_t layer,
    const float* q_dev,
    cudaStream_t main_stream,
    int32_t cap_override
) {
    const OasisGgmlStatus es = ensure_slot(slot_id);
    if (es != OasisGgmlStatus::OK) return es;
    auto* sp = slots_[static_cast<size_t>(slot_id)].get();
    const OasisGgmlStatus st = sp->submit_lookahead_f32(layer, q_dev, main_stream, cap_override);
    if (st != OasisGgmlStatus::OK) last_error_ = sp->last_error();
    return st;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::decode_append_batch_f32(
    int32_t layer,
    const int32_t* slot_ids,
    const int32_t* positions,
    int32_t n_tokens,
    const float* k_cur_dev,
    const float* v_cur_dev,
    void* gather_k,
    void* gather_v,
    void* gather_mask,
    int32_t* gather_rel_pos,
    cudaStream_t main_stream
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= cfg_.n_full_layers) return OasisGgmlStatus::OUT_OF_RANGE;
    if (!slot_ids || !positions || n_tokens < 1 || n_tokens > n_slots_) {
        last_error_ = "decode_append_batch_f32: invalid slot_ids, positions, or n_tokens";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    bool seen[kMaxSlots] = {};
    for (int32_t b = 0; b < n_tokens; ++b) {
        const int32_t s = slot_ids[b];
        if (s < 0 || s >= n_slots_) {
            last_error_ = "decode_append_batch_f32: slot_id out of range";
            return OasisGgmlStatus::OUT_OF_RANGE;
        }
        if (seen[s]) {
            last_error_ = "decode_append_batch_f32: duplicate slot_id in decode batch";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
        seen[s] = true;
    }

    if (has_prefill_scratch()) {
        release_prefill_scratch(main_stream);
    }

    const int64_t kv_tok_stride = static_cast<int64_t>(cfg_.n_head_kv) * cfg_.head_dim;
    for (int32_t b = 0; b < n_tokens; ++b) {
        const int32_t s = slot_ids[b];
        const OasisGgmlStatus es = ensure_slot(s);
        if (es != OasisGgmlStatus::OK) return es;

        auto* sp = slots_[static_cast<size_t>(s)].get();
        OasisGgmlStatus st = sp->wait_layer_ready(layer, main_stream);
        if (st != OasisGgmlStatus::OK) {
            last_error_ = sp->last_error();
            return st;
        }
        const float* k_b = (k_cur_dev != nullptr) ? (k_cur_dev + static_cast<int64_t>(b) * kv_tok_stride) : nullptr;
        const float* v_b = (v_cur_dev != nullptr) ? (v_cur_dev + static_cast<int64_t>(b) * kv_tok_stride) : nullptr;
        st = sp->append_decode_token_f32(layer, k_b, v_b, positions[b], main_stream);
        if (st != OasisGgmlStatus::OK) {
            last_error_ = sp->last_error();
            return st;
        }
    }

    if (gather_k != nullptr) {
        if (gather_v == nullptr ||
            (cfg_.enable_mask && gather_mask == nullptr) ||
            (cfg_.n_relative_extent > 0 && gather_rel_pos == nullptr)) {
            last_error_ = "decode_append_batch_f32: incomplete gather output pointers";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
        ScopedCudaDevice dev_guard(cfg_.device_id);
        if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(decode_gather)");

        const size_t kv_slice = hot_slab_slice_bytes();
        const size_t mask_slice = mask_slice_bytes();
        const size_t rel_slice = rel_pos_slice_bytes();
        const size_t li = static_cast<size_t>(layer);
        const void* base_k = (n_slots_ == 1) ? slots_[0]->layer_state(layer).hot_k : stacked_hot_k_[li];
        const void* base_v = (n_slots_ == 1) ? slots_[0]->layer_state(layer).hot_v : stacked_hot_v_[li];
        const void* base_m = (n_slots_ == 1) ? slots_[0]->layer_state(layer).attn_mask_f16
                                             : (cfg_.enable_mask ? stacked_mask_[li] : nullptr);
        const void* base_r = (n_slots_ == 1) ? static_cast<const void*>(slots_[0]->layer_state(layer).hot_rel_pos)
                                             : (cfg_.n_relative_extent > 0 ? static_cast<const void*>(stacked_rel_pos_[li]) : nullptr);

        for (int32_t b = 0; b < n_tokens; ++b) {
            const size_t s_idx = static_cast<size_t>(slot_ids[b]);
            const size_t b_idx = static_cast<size_t>(b);
            cudaError_t err = cudaMemcpyAsync(
                static_cast<uint8_t*>(gather_k) + b_idx * kv_slice,
                static_cast<const uint8_t*>(base_k) + s_idx * kv_slice,
                kv_slice, cudaMemcpyDeviceToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(gather_k)");
            err = cudaMemcpyAsync(
                static_cast<uint8_t*>(gather_v) + b_idx * kv_slice,
                static_cast<const uint8_t*>(base_v) + s_idx * kv_slice,
                kv_slice, cudaMemcpyDeviceToDevice, main_stream);
            if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(gather_v)");
            if (cfg_.enable_mask) {
                err = cudaMemcpyAsync(
                    static_cast<uint8_t*>(gather_mask) + b_idx * mask_slice,
                    static_cast<const uint8_t*>(base_m) + s_idx * mask_slice,
                    mask_slice, cudaMemcpyDeviceToDevice, main_stream);
                if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(gather_mask)");
            }
            if (cfg_.n_relative_extent > 0) {
                err = cudaMemcpyAsync(
                    reinterpret_cast<uint8_t*>(gather_rel_pos) + b_idx * rel_slice,
                    static_cast<const uint8_t*>(base_r) + s_idx * rel_slice,
                    rel_slice, cudaMemcpyDeviceToDevice, main_stream);
                if (err != cudaSuccess) return set_cuda_error(err, "cudaMemcpyAsync(gather_rel_pos)");
            }
        }
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::decode_lookahead_batch_f32(
    int32_t layer,
    const int32_t* slot_ids,
    int32_t n_tokens,
    const float* q_cur_dev,
    cudaStream_t main_stream,
    int32_t cap_override
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= cfg_.n_full_layers) return OasisGgmlStatus::OUT_OF_RANGE;
    if (!slot_ids || !q_cur_dev || n_tokens < 1 || n_tokens > n_slots_) {
        last_error_ = "decode_lookahead_batch_f32: invalid arguments";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    const int64_t q_tok_stride = static_cast<int64_t>(cfg_.n_head_q) * cfg_.head_dim;
    for (int32_t b = 0; b < n_tokens; ++b) {
        const int32_t s = slot_ids[b];
        const OasisGgmlStatus vs = validate_slot(s);
        if (vs != OasisGgmlStatus::OK) return vs;
        auto* sp = slots_[static_cast<size_t>(s)].get();
        if (!sp) return OasisGgmlStatus::NOT_INITIALIZED;
        const float* q_b = q_cur_dev + static_cast<int64_t>(b) * q_tok_stride;
        const OasisGgmlStatus st = sp->submit_lookahead_f32(layer, q_b, main_stream, cap_override);
        if (st != OasisGgmlStatus::OK) {
            last_error_ = sp->last_error();
            return st;
        }
    }
    return OasisGgmlStatus::OK;
}

namespace {

// Assemble one slot's sparse verify K/V slice [D, N_kv, H_kv] from:
//   - [0 .. W_toks)           : hot_k / hot_v (already HND [D, W_toks, H_kv], dtype F)
//   - [W_toks .. W_toks + K)  : cast from k_cur / v_cur (NHD [D, H_kv, K], F32) OR copy from owner_cur_k/v ([D, K, H_kv], F)
//   - [W_toks + K .. N_kv)    : 0
// When `stash_owner` is true, also saves the cast [W_toks .. W_toks + K) slice into owner_cur_k/v for shared-KV alias layers.
// Grid: (N_kv, H_kv), Block: (min(256, D))
template <typename F>
__global__ void oasis_verify_assemble_kv_kernel(
    const F* __restrict__ hot_k,
    const F* __restrict__ hot_v,
    const float* __restrict__ k_cur_f32,
    const float* __restrict__ v_cur_f32,
    F* __restrict__ owner_cur_k,
    F* __restrict__ owner_cur_v,
    F* __restrict__ dst_k,
    F* __restrict__ dst_v,
    int32_t D,
    int32_t H_kv,
    int32_t W_toks,
    int32_t K,
    int32_t N_kv,
    int32_t stash_owner
) {
    const int32_t j = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (j >= N_kv || h >= H_kv) return;

    const int64_t dst_off = (static_cast<int64_t>(h) * N_kv + j) * D;
    if (j < W_toks) {
        const int64_t hot_off = (static_cast<int64_t>(h) * W_toks + j) * D;
        for (int32_t d = static_cast<int32_t>(threadIdx.x); d < D; d += static_cast<int32_t>(blockDim.x)) {
            dst_k[dst_off + d] = hot_k[hot_off + d];
            dst_v[dst_off + d] = hot_v[hot_off + d];
        }
    } else if (j < W_toks + K) {
        const int32_t t = j - W_toks;
        // GGML_NHD layout [D, H_kv, K]: token t, head h, dim d (matches k_cur and shared commit)
        const int64_t cur_off = (static_cast<int64_t>(t) * H_kv + h) * D;
        if (k_cur_f32 != nullptr) {
            for (int32_t d = static_cast<int32_t>(threadIdx.x); d < D; d += static_cast<int32_t>(blockDim.x)) {
                const F kv_k = from_f32<F>(k_cur_f32[cur_off + d]);
                const F kv_v = from_f32<F>(v_cur_f32[cur_off + d]);
                dst_k[dst_off + d] = kv_k;
                dst_v[dst_off + d] = kv_v;
                if (stash_owner) {
                    owner_cur_k[cur_off + d] = kv_k;
                    owner_cur_v[cur_off + d] = kv_v;
                }
            }
        } else {
            // Shared-KV alias layer: copy owner's staged K/V slice
            for (int32_t d = static_cast<int32_t>(threadIdx.x); d < D; d += static_cast<int32_t>(blockDim.x)) {
                dst_k[dst_off + d] = owner_cur_k[cur_off + d];
                dst_v[dst_off + d] = owner_cur_v[cur_off + d];
            }
        }
    } else {
        const F zero_val = from_f32<F>(0.0f);
        for (int32_t d = static_cast<int32_t>(threadIdx.x); d < D; d += static_cast<int32_t>(blockDim.x)) {
            dst_k[dst_off + d] = zero_val;
            dst_v[dst_off + d] = zero_val;
        }
    }
}

// Build one slot's sparse verify mask [N_kv, K, mask_heads] (F16) and optional rel_pos [N_kv, K] (I32).
// Grid: (K, mask_heads), Block: (256)
__global__ void oasis_verify_mask_relpos_kernel(
    const __half* __restrict__ hot_mask,    // [W_toks, mask_n_q_pad, mask_heads]
    const int32_t* __restrict__ hot_rel,    // [W_toks] or nullptr
    __half* __restrict__ dst_mask,          // [N_kv, K, mask_heads]
    int32_t* __restrict__ dst_rel,          // [N_kv, K] or nullptr
    int32_t W_toks,
    int32_t mask_n_q_pad,
    int32_t mask_heads,
    int32_t K,
    int32_t N_kv,
    int32_t causal,
    int32_t n_rel_extent
) {
    const int32_t t  = static_cast<int32_t>(blockIdx.x);
    const int32_t hm = static_cast<int32_t>(blockIdx.y);
    if (t >= K || hm >= mask_heads) return;

    const __half* hot_row = (hot_mask != nullptr) ? (hot_mask + static_cast<int64_t>(hm) * mask_n_q_pad * W_toks) : nullptr;
    __half* dst_row = dst_mask + (static_cast<int64_t>(hm) * K + t) * N_kv;
    int32_t* rel_row = (dst_rel != nullptr && hm == 0) ? (dst_rel + static_cast<int64_t>(t) * N_kv) : nullptr;

    const __half h_zero = __float2half(0.0f);
    const __half h_ninf = __float2half(-INFINITY);

    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < N_kv; j += static_cast<int32_t>(blockDim.x)) {
        if (j < W_toks) {
            dst_row[j] = (hot_row != nullptr) ? hot_row[j] : h_zero;
            if (rel_row != nullptr) {
                const int32_t d_prev = hot_rel[j];
                const int32_t dist = (d_prev < n_rel_extent) ? (d_prev + t + 1) : n_rel_extent;
                rel_row[j] = (dist >= 0 && dist < n_rel_extent) ? dist : n_rel_extent;
            }
        } else if (j < W_toks + K) {
            const int32_t s = j - W_toks;
            const bool valid = (!causal || s <= t);
            dst_row[j] = valid ? h_zero : h_ninf;
            if (rel_row != nullptr) {
                const int32_t dist = t - s;
                rel_row[j] = (dist >= 0 && dist < n_rel_extent) ? dist : n_rel_extent;
            }
        } else {
            dst_row[j] = h_ninf;
            if (rel_row != nullptr) {
                rel_row[j] = n_rel_extent;
            }
        }
    }
}

}  // namespace

OasisGgmlStatus OasisGgmlMultiSlotPool::ensure_verify_scratch(
    int32_t n_batch_slots,
    int32_t verify_tokens_per_seq,
    void** out_k,
    void** out_v,
    void** out_mask,
    int32_t** out_rel_pos,
    size_t* out_kv_bytes,
    size_t* out_mask_bytes,
    size_t* out_rel_pos_bytes,
    int32_t* out_kv_len
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (verify_tokens_per_seq < 1 || verify_tokens_per_seq > kMaxVerifyTokens ||
        n_batch_slots < 1 || n_batch_slots > n_slots_) {
        last_error_ = "ensure_verify_scratch: invalid verify_tokens_per_seq or n_batch_slots";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }

    const int32_t W_toks = cfg_.hot_kv_len();
    const int32_t req_kv_len = ((W_toks + verify_tokens_per_seq + 255) / 256) * 256;
    const size_t mask_heads = static_cast<size_t>(std::max<int32_t>(1, cfg_.mask_head_count()));

    const bool need_alloc =
        (verify_k_ == nullptr) ||
        (req_kv_len > verify_cap_kv_len_) ||
        (verify_tokens_per_seq > verify_cap_k_) ||
        (n_batch_slots > verify_cap_slots_);

    if (need_alloc) {
        const int32_t new_kv_len = std::max(req_kv_len, verify_cap_kv_len_);
        const int32_t new_k      = std::max(verify_tokens_per_seq, verify_cap_k_);
        const int32_t new_slots  = std::max(n_batch_slots, verify_cap_slots_);

        const size_t kv_bytes = static_cast<size_t>(new_slots) *
                                static_cast<size_t>(cfg_.n_head_kv) *
                                static_cast<size_t>(new_kv_len) *
                                static_cast<size_t>(cfg_.head_dim) * sizeof(uint16_t);
        const size_t mask_bytes = static_cast<size_t>(new_slots) * mask_heads * static_cast<size_t>(new_k) *
                                  static_cast<size_t>(new_kv_len) * sizeof(uint16_t);
        const size_t rel_bytes = (cfg_.n_relative_extent > 0)
            ? (static_cast<size_t>(new_slots) * static_cast<size_t>(new_k) *
               static_cast<size_t>(new_kv_len) * sizeof(int32_t))
            : 0u;

        ScopedCudaDevice dev_guard(cfg_.device_id);
        if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(ensure_verify_scratch)");

        // Sync before freeing any prior verify scratch to avoid UAF on in-flight work.
        if (verify_k_ != nullptr) {
            cudaError_t sync_err = cudaDeviceSynchronize();
            if (sync_err != cudaSuccess) return set_cuda_error(sync_err, "cudaDeviceSynchronize(grow_verify_scratch)");
            release_verify_scratch(nullptr);
        }

        auto fail_cleanup = [&](cudaError_t err, const char* ctx) -> OasisGgmlStatus {
            release_verify_scratch(nullptr);
            return set_cuda_error(err, ctx);
        };

        cudaError_t err = cudaMalloc(&verify_k_, kv_bytes);
        if (err != cudaSuccess) return fail_cleanup(err, "cudaMalloc(verify_k)");
        err = cudaMalloc(&verify_v_, kv_bytes);
        if (err != cudaSuccess) return fail_cleanup(err, "cudaMalloc(verify_v)");
        if (mask_bytes > 0u) {
            err = cudaMalloc(&verify_mask_, mask_bytes);
            if (err != cudaSuccess) return fail_cleanup(err, "cudaMalloc(verify_mask)");
        }
        if (rel_bytes > 0u) {
            err = cudaMalloc(&verify_rel_pos_, rel_bytes);
            if (err != cudaSuccess) return fail_cleanup(err, "cudaMalloc(verify_rel_pos)");
        }

        // Allocate tiny K-token owner staging buffers only for owner layers that have shared-KV aliases.
        verify_owner_k_.assign(static_cast<size_t>(cfg_.n_full_layers), nullptr);
        verify_owner_v_.assign(static_cast<size_t>(cfg_.n_full_layers), nullptr);
        const size_t owner_bytes = static_cast<size_t>(new_slots) *
                                   static_cast<size_t>(cfg_.n_head_kv) *
                                   static_cast<size_t>(new_k) *
                                   static_cast<size_t>(cfg_.head_dim) * sizeof(uint16_t);
        for (int32_t l = 0; l < cfg_.n_full_layers; ++l) {
            if (layer_has_aliases_[static_cast<size_t>(l)]) {
                err = cudaMalloc(&verify_owner_k_[static_cast<size_t>(l)], owner_bytes);
                if (err != cudaSuccess) return fail_cleanup(err, "cudaMalloc(verify_owner_k)");
                err = cudaMalloc(&verify_owner_v_[static_cast<size_t>(l)], owner_bytes);
                if (err != cudaSuccess) return fail_cleanup(err, "cudaMalloc(verify_owner_v)");
            }
        }

        verify_kv_bytes_      = kv_bytes;
        verify_mask_bytes_    = mask_bytes;
        verify_rel_pos_bytes_ = rel_bytes;
        verify_cap_kv_len_    = new_kv_len;
        verify_cap_k_         = new_k;
        verify_cap_slots_     = new_slots;
    }

    if (out_k) *out_k = verify_k_;
    if (out_v) *out_v = verify_v_;
    if (out_mask) *out_mask = verify_mask_;
    if (out_rel_pos) *out_rel_pos = verify_rel_pos_;
    if (out_kv_bytes) *out_kv_bytes = verify_kv_bytes_;
    if (out_mask_bytes) *out_mask_bytes = verify_mask_bytes_;
    if (out_rel_pos_bytes) *out_rel_pos_bytes = verify_rel_pos_bytes_;
    if (out_kv_len) *out_kv_len = verify_cap_kv_len_;
    return OasisGgmlStatus::OK;
}

void OasisGgmlMultiSlotPool::release_verify_scratch(cudaStream_t stream) {
    if (!verify_k_ && !verify_v_ && !verify_mask_ && !verify_rel_pos_ &&
        verify_owner_k_.empty() && verify_owner_v_.empty()) {
        return;
    }
    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (stream != nullptr) {
        (void) cudaStreamSynchronize(stream);
    }
    if (verify_k_) (void) cudaFree(verify_k_);
    if (verify_v_) (void) cudaFree(verify_v_);
    if (verify_mask_) (void) cudaFree(verify_mask_);
    if (verify_rel_pos_) (void) cudaFree(verify_rel_pos_);
    for (void* p : verify_owner_k_) { if (p) (void) cudaFree(p); }
    for (void* p : verify_owner_v_) { if (p) (void) cudaFree(p); }
    verify_k_ = nullptr;
    verify_v_ = nullptr;
    verify_mask_ = nullptr;
    verify_rel_pos_ = nullptr;
    verify_kv_bytes_ = 0;
    verify_mask_bytes_ = 0;
    verify_rel_pos_bytes_ = 0;
    verify_cap_kv_len_ = 0;
    verify_cap_k_ = 0;
    verify_cap_slots_ = 0;
    verify_owner_k_.clear();
    verify_owner_v_.clear();
}

OasisGgmlStatus OasisGgmlMultiSlotPool::verify_prepare_batch_f32(
    int32_t layer,
    const int32_t* slot_ids,
    const int32_t* start_positions,
    int32_t n_batch_slots,
    int32_t verify_tokens_per_seq,
    int32_t total_kv_len,
    bool causal,
    const float* k_cur_dev,
    const float* v_cur_dev,
    void* dst_k_dev,
    void* dst_v_dev,
    void* dst_mask_dev,
    int32_t* dst_rel_pos_dev,
    cudaStream_t main_stream
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= cfg_.n_full_layers) return OasisGgmlStatus::OUT_OF_RANGE;
    if (!slot_ids || !start_positions || !dst_k_dev || !dst_v_dev || !dst_mask_dev ||
        n_batch_slots < 1 || n_batch_slots > n_slots_ ||
        verify_tokens_per_seq < 1 || verify_tokens_per_seq > kMaxVerifyTokens) {
        last_error_ = "verify_prepare_batch_f32: invalid arguments";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (cfg_.n_relative_extent > 0 && !dst_rel_pos_dev) {
        last_error_ = "verify_prepare_batch_f32: dst_rel_pos_dev is null";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const int32_t W_toks = cfg_.hot_kv_len();
    if (total_kv_len < W_toks + verify_tokens_per_seq) {
        last_error_ = "verify_prepare_batch_f32: total_kv_len too small";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const bool uses_internal_scratch =
        (verify_k_ != nullptr && dst_k_dev == verify_k_) ||
        (verify_v_ != nullptr && dst_v_dev == verify_v_) ||
        (verify_mask_ != nullptr && dst_mask_dev == verify_mask_) ||
        (verify_rel_pos_ != nullptr && dst_rel_pos_dev == verify_rel_pos_);
    if (uses_internal_scratch &&
        (n_batch_slots > verify_cap_slots_ ||
         verify_tokens_per_seq > verify_cap_k_ ||
         total_kv_len > verify_cap_kv_len_)) {
        last_error_ = "verify_prepare_batch_f32: internal verify scratch undersized for (n_batch_slots, K, total_kv_len)";
        return OasisGgmlStatus::OUT_OF_RANGE;
    }
    const bool is_shared = cfg_.is_shared_layer(layer);
    const int32_t src_layer = cfg_.kv_source_layer(layer);
    if (!is_shared && (!k_cur_dev || !v_cur_dev)) {
        last_error_ = "verify_prepare_batch_f32: owning layer requires k_cur_dev and v_cur_dev";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const bool stash_owner = (!is_shared && layer_has_aliases_[static_cast<size_t>(layer)]);
    if ((stash_owner || is_shared) &&
        (static_cast<size_t>(src_layer) >= verify_owner_k_.size() ||
         verify_owner_k_[static_cast<size_t>(src_layer)] == nullptr ||
         verify_owner_v_[static_cast<size_t>(src_layer)] == nullptr ||
         n_batch_slots > verify_cap_slots_ ||
         verify_tokens_per_seq > verify_cap_k_)) {
        last_error_ = "verify_prepare_batch_f32: missing or undersized verify_owner scratch for shared-KV layer";
        return OasisGgmlStatus::NOT_INITIALIZED;
    }

    bool seen[kMaxSlots] = {};
    for (int32_t b = 0; b < n_batch_slots; ++b) {
        const int32_t s = slot_ids[b];
        if (s < 0 || s >= n_slots_) {
            last_error_ = "verify_prepare_batch_f32: slot_id out of range";
            return OasisGgmlStatus::OUT_OF_RANGE;
        }
        if (seen[s]) {
            last_error_ = "verify_prepare_batch_f32: duplicate slot_id in verify batch";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
        seen[s] = true;
        if (start_positions[b] < 0 || start_positions[b] + verify_tokens_per_seq > cfg_.max_seq_len) {
            last_error_ = "verify_prepare_batch_f32: start_position + verify_tokens_per_seq out of range";
            return OasisGgmlStatus::OUT_OF_RANGE;
        }
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(verify_prepare)");

    const int32_t D = cfg_.head_dim;
    const int32_t H_kv = cfg_.n_head_kv;
    const int32_t mask_heads = std::max<int32_t>(1, cfg_.mask_head_count());
    const int32_t mask_pad = std::max<int32_t>(1, cfg_.mask_n_q_pad);
    const int64_t kv_tok_stride = static_cast<int64_t>(H_kv) * D;
    const size_t dst_kv_slot_elems = static_cast<size_t>(H_kv) * static_cast<size_t>(total_kv_len) * static_cast<size_t>(D);
    const size_t owner_slot_elems  = static_cast<size_t>(H_kv) * static_cast<size_t>(verify_tokens_per_seq) * static_cast<size_t>(D);
    const size_t dst_mask_slot_elems = static_cast<size_t>(mask_heads) * static_cast<size_t>(verify_tokens_per_seq) * static_cast<size_t>(total_kv_len);
    const size_t dst_rel_slot_elems  = static_cast<size_t>(verify_tokens_per_seq) * static_cast<size_t>(total_kv_len);

    const unsigned int kv_block = static_cast<unsigned int>(std::min<int32_t>(256, std::max<int32_t>(32, D)));
    const dim3 kv_grid(static_cast<unsigned int>(total_kv_len), static_cast<unsigned int>(H_kv));
    const dim3 mask_grid(static_cast<unsigned int>(verify_tokens_per_seq), static_cast<unsigned int>(mask_heads));

    for (int32_t b = 0; b < n_batch_slots; ++b) {
        const int32_t s = slot_ids[b];
        OasisGgmlStatus st = ensure_slot(s);
        if (st != OasisGgmlStatus::OK) return st;
        auto* sp = slots_[static_cast<size_t>(s)].get();

        // Wait for any pending background lookahead on this slot+layer AND refresh hot_mask/rel_pos
        // so newly prefetched sparse blocks are unmasked before copying into verify_mask.
        st = sp->wait_layer_ready(layer, main_stream);
        if (st != OasisGgmlStatus::OK) {
            last_error_ = sp->last_error();
            return st;
        }
        st = sp->sync_layer_host_state_if_dirty(layer, main_stream);
        if (st != OasisGgmlStatus::OK) {
            last_error_ = sp->last_error();
            return st;
        }
        const int32_t cur_seq_len = sp->layer_state(layer).seq_len;
        if (start_positions[b] != cur_seq_len) {
            last_error_ = "verify_prepare_batch_f32: start_pos (" + std::to_string(start_positions[b]) +
                          ") != slot seq_len (" + std::to_string(cur_seq_len) + ")";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
        if (cfg_.enable_mask || cfg_.n_relative_extent > 0) {
            st = sp->refresh_mask(layer, main_stream);
            if (st != OasisGgmlStatus::OK) {
                last_error_ = sp->last_error();
                return st;
            }
        }

        const auto& lst = sp->layer_state(layer);
        const float* k_b = is_shared ? nullptr : (k_cur_dev + static_cast<int64_t>(b) * verify_tokens_per_seq * kv_tok_stride);
        const float* v_b = is_shared ? nullptr : (v_cur_dev + static_cast<int64_t>(b) * verify_tokens_per_seq * kv_tok_stride);
        void* owner_k_b = (stash_owner || is_shared)
            ? static_cast<void*>(static_cast<uint16_t*>(verify_owner_k_[static_cast<size_t>(src_layer)]) + static_cast<size_t>(b) * owner_slot_elems)
            : nullptr;
        void* owner_v_b = (stash_owner || is_shared)
            ? static_cast<void*>(static_cast<uint16_t*>(verify_owner_v_[static_cast<size_t>(src_layer)]) + static_cast<size_t>(b) * owner_slot_elems)
            : nullptr;
        void* dst_k_b = static_cast<uint16_t*>(dst_k_dev) + static_cast<size_t>(b) * dst_kv_slot_elems;
        void* dst_v_b = static_cast<uint16_t*>(dst_v_dev) + static_cast<size_t>(b) * dst_kv_slot_elems;

        if (cfg_.kv_dtype == OasisGgmlDType::F16) {
            oasis_verify_assemble_kv_kernel<__half><<<kv_grid, kv_block, 0, main_stream>>>(
                static_cast<const __half*>(lst.hot_k),
                static_cast<const __half*>(lst.hot_v),
                k_b, v_b,
                static_cast<__half*>(owner_k_b),
                static_cast<__half*>(owner_v_b),
                static_cast<__half*>(dst_k_b),
                static_cast<__half*>(dst_v_b),
                D, H_kv, W_toks, verify_tokens_per_seq, total_kv_len,
                stash_owner ? 1 : 0);
        } else {
            oasis_verify_assemble_kv_kernel<oasis_bf16><<<kv_grid, kv_block, 0, main_stream>>>(
                static_cast<const oasis_bf16*>(lst.hot_k),
                static_cast<const oasis_bf16*>(lst.hot_v),
                k_b, v_b,
                static_cast<oasis_bf16*>(owner_k_b),
                static_cast<oasis_bf16*>(owner_v_b),
                static_cast<oasis_bf16*>(dst_k_b),
                static_cast<oasis_bf16*>(dst_v_b),
                D, H_kv, W_toks, verify_tokens_per_seq, total_kv_len,
                stash_owner ? 1 : 0);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return set_cuda_error(err, "oasis_verify_assemble_kv_kernel");

        {
            __half* dst_m_b = static_cast<__half*>(dst_mask_dev) + static_cast<size_t>(b) * dst_mask_slot_elems;
            int32_t* dst_r_b = (cfg_.n_relative_extent > 0)
                ? (dst_rel_pos_dev + static_cast<size_t>(b) * dst_rel_slot_elems)
                : nullptr;
            oasis_verify_mask_relpos_kernel<<<mask_grid, 256, 0, main_stream>>>(
                cfg_.enable_mask ? static_cast<const __half*>(lst.attn_mask_f16) : nullptr,
                lst.hot_rel_pos,
                dst_m_b,
                dst_r_b,
                W_toks, mask_pad, mask_heads, verify_tokens_per_seq, total_kv_len,
                causal ? 1 : 0,
                cfg_.n_relative_extent);
            err = cudaGetLastError();
            if (err != cudaSuccess) return set_cuda_error(err, "oasis_verify_mask_relpos_kernel");
        }
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::verify_commit_batch_f32(
    int32_t layer,
    const int32_t* slot_ids,
    const int32_t* start_positions,
    int32_t n_batch_slots,
    int32_t verify_tokens_per_seq,
    const float* q_cur_dev,
    const float* k_cur_dev,
    const float* v_cur_dev,
    cudaStream_t main_stream,
    int32_t cap_override
) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= cfg_.n_full_layers) return OasisGgmlStatus::OUT_OF_RANGE;
    if (!slot_ids || !start_positions || !q_cur_dev ||
        n_batch_slots < 1 || n_batch_slots > n_slots_ ||
        verify_tokens_per_seq < 1 || verify_tokens_per_seq > kMaxVerifyTokens) {
        last_error_ = "verify_commit_batch_f32: invalid arguments";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    const bool is_shared = cfg_.is_shared_layer(layer);
    const int32_t src_layer = cfg_.kv_source_layer(layer);
    if (!is_shared && (!k_cur_dev || !v_cur_dev)) {
        last_error_ = "verify_commit_batch_f32: owning layer requires k_cur_dev and v_cur_dev";
        return OasisGgmlStatus::INVALID_ARGUMENT;
    }
    if (is_shared &&
        (static_cast<size_t>(src_layer) >= verify_owner_k_.size() ||
         verify_owner_k_[static_cast<size_t>(src_layer)] == nullptr ||
         verify_owner_v_[static_cast<size_t>(src_layer)] == nullptr ||
         n_batch_slots > verify_cap_slots_ ||
         verify_tokens_per_seq > verify_cap_k_)) {
        last_error_ = "verify_commit_batch_f32: shared-KV verify requires ensure_verify_scratch + owner verify_prepare first";
        return OasisGgmlStatus::NOT_INITIALIZED;
    }

    bool seen[kMaxSlots] = {};
    for (int32_t b = 0; b < n_batch_slots; ++b) {
        const int32_t s = slot_ids[b];
        if (s < 0 || s >= n_slots_) {
            last_error_ = "verify_commit_batch_f32: slot_id out of range";
            return OasisGgmlStatus::OUT_OF_RANGE;
        }
        if (seen[s]) {
            last_error_ = "verify_commit_batch_f32: duplicate slot_id in verify batch";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
        seen[s] = true;
        if (start_positions[b] < 0 || start_positions[b] + verify_tokens_per_seq > cfg_.max_seq_len) {
            last_error_ = "verify_commit_batch_f32: start_position + verify_tokens_per_seq out of range";
            return OasisGgmlStatus::OUT_OF_RANGE;
        }
    }

    // Validate all slots and sequence lengths upfront before mutating any slot.
    for (int32_t b = 0; b < n_batch_slots; ++b) {
        const int32_t s = slot_ids[b];
        OasisGgmlStatus st = ensure_slot(s);
        if (st != OasisGgmlStatus::OK) return st;
        auto* sp = slots_[static_cast<size_t>(s)].get();
        st = sp->sync_layer_host_state_if_dirty(layer, main_stream);
        if (st != OasisGgmlStatus::OK) {
            last_error_ = sp->last_error();
            return st;
        }
        const int32_t cur_seq_len = sp->layer_state(layer).seq_len;
        if (start_positions[b] != cur_seq_len) {
            last_error_ = "verify_commit_batch_f32: start_pos (" + std::to_string(start_positions[b]) +
                          ") != slot seq_len (" + std::to_string(cur_seq_len) + ")";
            return OasisGgmlStatus::INVALID_ARGUMENT;
        }
        if (is_shared) {
            st = sp->sync_layer_host_state_if_dirty(src_layer, main_stream);
            if (st != OasisGgmlStatus::OK) {
                last_error_ = sp->last_error();
                return st;
            }
            if (sp->layer_state(src_layer).seq_len != start_positions[b] + verify_tokens_per_seq) {
                last_error_ = "verify_commit_batch_f32: shared layer owner must commit verify batch first";
                return OasisGgmlStatus::OUT_OF_RANGE;
            }
        }
    }

    ScopedCudaDevice dev_guard(cfg_.device_id);
    if (dev_guard.err != cudaSuccess) return set_cuda_error(dev_guard.err, "ScopedCudaDevice(verify_commit)");

    const int64_t kv_tok_stride = static_cast<int64_t>(cfg_.n_head_kv) * cfg_.head_dim;
    const int64_t q_tok_stride  = static_cast<int64_t>(cfg_.n_head_q) * cfg_.head_dim;
    const int32_t B = cfg_.block_size;
    const unsigned int threads = 256;
    const unsigned int blocks  = static_cast<unsigned int>((kv_tok_stride + threads - 1) / threads);

    for (int32_t b = 0; b < n_batch_slots; ++b) {
        const int32_t s = slot_ids[b];
        auto* sp = slots_[static_cast<size_t>(s)].get();
        OasisGgmlStatus st = OasisGgmlStatus::OK;
        if (is_shared) {
            st = sp->wait_layer_ready(layer, main_stream);
            if (st != OasisGgmlStatus::OK) {
                last_error_ = sp->last_error();
                return st;
            }
            auto& lst = sp->layers_[static_cast<size_t>(layer)];
            const uint16_t* ok_base = static_cast<const uint16_t*>(verify_owner_k_[static_cast<size_t>(src_layer)]);
            const uint16_t* ov_base = static_cast<const uint16_t*>(verify_owner_v_[static_cast<size_t>(src_layer)]);
            for (int32_t t = 0; t < verify_tokens_per_seq; ++t) {
                const int32_t pos = start_positions[b] + t;
                const int32_t blk = pos / B;
                const int32_t off = pos - blk * B;
                if (pos > 0 && off == 0) {
                    st = sp->begin_new_block(layer, blk, main_stream);
                    if (st != OasisGgmlStatus::OK) {
                        last_error_ = sp->last_error();
                        return st;
                    }
                }
                const int32_t dst_slot = (blk < cfg_.sink_blocks) ? blk : cfg_.tail_slot();
                const int64_t tok_idx = static_cast<int64_t>(b) * verify_tokens_per_seq + t;
                const void* ok_bt = static_cast<const void*>(ok_base + tok_idx * kv_tok_stride);
                const void* ov_bt = static_cast<const void*>(ov_base + tok_idx * kv_tok_stride);
                if (cfg_.kv_dtype == OasisGgmlDType::F16) {
                    dispatch_append_decode<__half, __half>(cfg_, lst, ok_bt, ov_bt, blk, off, dst_slot, blocks, threads, main_stream);
                } else {
                    dispatch_append_decode<oasis_bf16, oasis_bf16>(cfg_, lst, ok_bt, ov_bt, blk, off, dst_slot, blocks, threads, main_stream);
                }
                cudaError_t err = cudaGetLastError();
                if (err != cudaSuccess) return set_cuda_error(err, "append_decode_token_kernel(verify_shared)");
                lst.seq_len = pos + 1;
            }
            set_i32_scalar_kernel<<<1, 1, 0, main_stream>>>(lst.d_seq_len, lst.seq_len);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return set_cuda_error(err, "set_i32_scalar_kernel(verify_shared)");
            st = sp->refresh_mask(layer, main_stream);
            if (st != OasisGgmlStatus::OK) {
                last_error_ = sp->last_error();
                return st;
            }
        } else {
            for (int32_t t = 0; t < verify_tokens_per_seq; ++t) {
                const int64_t tok_idx = static_cast<int64_t>(b) * verify_tokens_per_seq + t;
                const float* k_bt = k_cur_dev + tok_idx * kv_tok_stride;
                const float* v_bt = v_cur_dev + tok_idx * kv_tok_stride;
                st = sp->append_decode_token_f32(layer, k_bt, v_bt, start_positions[b] + t, main_stream);
                if (st != OasisGgmlStatus::OK) {
                    last_error_ = sp->last_error();
                    return st;
                }
            }
        }
        const int64_t last_tok_idx = static_cast<int64_t>(b) * verify_tokens_per_seq + (verify_tokens_per_seq - 1);
        const float* q_last = q_cur_dev + last_tok_idx * q_tok_stride;
        st = sp->submit_lookahead_f32(layer, q_last, main_stream, cap_override);
        if (st != OasisGgmlStatus::OK) {
            last_error_ = sp->last_error();
            return st;
        }
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::join_all_pending_to_stream(cudaStream_t main_stream) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    for (auto& sp : slots_) {
        if (sp && sp->has_pending_lookahead()) {
            const OasisGgmlStatus st = sp->join_all_pending_to_stream(main_stream);
            if (st != OasisGgmlStatus::OK) {
                last_error_ = sp->last_error();
                return st;
            }
        }
    }
    return OasisGgmlStatus::OK;
}

OasisGgmlStatus OasisGgmlMultiSlotPool::join_bg_in_capture(cudaStream_t main_stream) {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    if (n_slots_ == 1 && slots_[0] && slots_[0]->has_bg_forked_in_capture()) {
        const OasisGgmlStatus st = slots_[0]->join_bg_in_capture(main_stream);
        if (st != OasisGgmlStatus::OK) {
            last_error_ = slots_[0]->last_error();
            return st;
        }
    }
    return OasisGgmlStatus::OK;
}

void OasisGgmlMultiSlotPool::mark_device_state_dirty() noexcept {
    for (auto& sp : slots_) {
        if (sp) sp->mark_device_state_dirty();
    }
}

OasisGgmlStatus OasisGgmlMultiSlotPool::sync_background() {
    if (!initialized_) return OasisGgmlStatus::NOT_INITIALIZED;
    for (auto& sp : slots_) {
        if (sp) {
            const OasisGgmlStatus st = sp->sync_background();
            if (st != OasisGgmlStatus::OK) {
                last_error_ = sp->last_error();
                return st;
            }
        }
    }
    return OasisGgmlStatus::OK;
}

bool OasisGgmlMultiSlotPool::has_pending_lookahead() const noexcept {
    for (const auto& sp : slots_) {
        if (sp && sp->has_pending_lookahead()) return true;
    }
    return false;
}

bool OasisGgmlMultiSlotPool::has_bg_forked_in_capture() const noexcept {
    return n_slots_ == 1 && slots_[0] && slots_[0]->has_bg_forked_in_capture();
}

OasisGgmlStatus OasisGgmlMultiSlotPool::get_hot_kv_ptrs(
    int32_t layer,
    OasisGgmlHotKvView* out_view
) const {
    if (!initialized_ || !slots_[0]) return OasisGgmlStatus::NOT_INITIALIZED;
    if (layer < 0 || layer >= cfg_.n_full_layers) return OasisGgmlStatus::OUT_OF_RANGE;
    if (!out_view) return OasisGgmlStatus::INVALID_ARGUMENT;

    const OasisGgmlStatus st = slots_[0]->get_hot_kv_ptrs(layer, out_view);
    if (st != OasisGgmlStatus::OK) return st;

    if (n_slots_ > 1) {
        const size_t li = static_cast<size_t>(layer);
        out_view->k_data = stacked_hot_k_[li];
        out_view->v_data = stacked_hot_v_[li];
        out_view->mask_f16_data = cfg_.enable_mask ? stacked_mask_[li] : nullptr;
        out_view->rel_pos_data = (cfg_.n_relative_extent > 0) ? stacked_rel_pos_[li] : nullptr;
        out_view->ne[3] = n_slots_;
        if (cfg_.enable_mask) {
            out_view->mask_ne[3] = n_slots_;
        }
        if (cfg_.n_relative_extent > 0 && out_view->rel_pos_data != nullptr) {
            out_view->rel_pos_ne[1] = n_slots_;
        }
    }
    return OasisGgmlStatus::OK;
}

}  // namespace oasiskv
