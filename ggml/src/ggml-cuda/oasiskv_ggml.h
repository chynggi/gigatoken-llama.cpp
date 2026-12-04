#pragma once

// ============================================================================
// OasisKV Core for llama.cpp / ggml (C++17 + CUDA)
// ============================================================================
//
// Zero-dependency C++17/CUDA memory pool implementing OasisKV's Hot-Slab +
// Shrunk-Box Quest + Head-Wise Indirection + Zero-Copy UVA INT8 Host Tier
// for unmodified `ggml_flash_attn_ext`.
//
// GGML Tensor Layout Notes (CRITICAL — GGML is column-major, ne[0] innermost):
//   1) `OASIS_LAYOUT_GGML_HND` (Recommended, zero-transpose contiguous FA layout):
//      - GGML logical shape : ne = [D, W * B, H_kv, 1]
//      - GGML byte strides  : nb = [elem, D*elem, W*B*D*elem, H_kv*W*B*D*elem]
//      - C/C++ row-major    : [H_kv, W, B, D]
//      - Flat element offset: (((h * W + slot) * B + tok) * D) + d
//      - Every `(head, block)` is 100% contiguous (`B * D` elements), maximizing
//        PCIe UVA coalescing and matching `ggml_flash_attn_ext` directly with
//        zero permute/transpose.
//
//   2) `OASIS_LAYOUT_GGML_NHD` (Drop-in `llama_kv_cache` unified buffer layout):
//      - GGML storage shape : ne = [D * H_kv, W * B, 1, 1]
//        reshaped to [D, H_kv, W * B, 1] and permuted (0, 2, 1, 3) for FA ->
//        ne = [D, W * B, H_kv, 1], nb = [elem, H_kv*D*elem, D*elem, ...]
//      - C/C++ row-major    : [W, B, H_kv, D]
//      - Flat element offset: (((slot * B + tok) * H_kv + h) * D) + d
//      - Each token vector `d in [0, D)` is contiguous and 128-bit aligned for
//        `D % 8 == 0` (F16/BF16), so existing `llama_kv_cache` graph views work
//        without modifying view construction.
//
//   3) GQA Attention Mask for `ggml_flash_attn_ext`:
//      - `ggml_flash_attn_ext` indexes the mask head dimension as `iq2 % mask->ne[2]`
//        (NOT `iq2 / G`).
//      - By default (when `layer_retrieval_head_masks` is empty), all KV heads share
//        identical slot occupancy (`gpu_to_cpu[h, s] >= 0`), so the mask is emitted as
//        a shared single-head tensor:
//          mask_ne = [W * B, mask_n_q_pad, 1, 1]     (GGML_TYPE_F16)
//        which enables `gqa_opt_applies == true` (required for D=512 MMA FlashAttention)
//        and `ggml_flash_attn_ext_add_indexed_bias` (Inkling 2 relative bias).
//      - When per-head `layer_retrieval_head_masks` is active (non-empty), KV heads may
//        have different slot occupancy (retrieval vs local-only), so the mask expands to:
//          mask_ne = [W * B, mask_n_q_pad, H_q, 1]   (GGML_TYPE_F16)
//        where query head `iq` copies KV head `iq / (H_q / H_kv)`.
//      - Choose `W * B` as a multiple of 256 (e.g. `W = 128, B = 16 -> 2048`) to
//        match `ggml_flash_attn_ext` CUDA tile alignment with zero extra padding.
//
// Pinned Host Tier Layout (always contiguous per head/block for PCIe coalescing):
//   - `host_k_i8`, `host_v_i8`       : int8_t [H_kv, M, B, D]  (row-major)
//   - `host_k_scale`, `host_v_scale` : float  [H_kv, M, B]     (FP32 per-token)
//
// GPU Index Layouts:
//   1) `OasisIndexMode::QUEST_INT8`:
//      - `idx_k_min`, `idx_k_max`             : int8_t [H_kv, M, D]
//      - `idx_k_min_scale`, `idx_k_max_scale` : float  [H_kv, M]
//      - Strict outward rounding with 1-ULP guard:
//          q_min * s_min <= k_min  and  q_max * s_max >= k_max  (exact IEEE-754)
//   2) `OasisIndexMode::SPHERE_INT4` (3.82x smaller index, D in {64, 128, 192, 256, 320, 512}):
//      - `sphere_packed` : uint8_t [H_kv, M, D/2]  (pairs of signed INT4 in [-7, 7], nibble + 8)
//      - `sphere_scale`  : float   [H_kv, M]       (FP32 scale >= 1e-30)
//      - `sphere_radii`  : __half  [H_kv, M, 2]    (FP16 Euclidean (r_rope, r_nope) radii)
//      - `d_wht_signs_`  : float   [D]             (deterministic +/-1.0f WHT sign vector)
// ============================================================================

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#if defined(__HIP__) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(GGML_USE_HIP)
// ROCm/HIP (clang -x hip does not define __CUDACC__). Map to the HIP handle types with the same
// #define spelling as ggml-cuda/vendors/hip.h, so this header is safe before or after it.
#include <hip/hip_runtime_api.h>
#ifndef cudaStream_t
#define cudaStream_t hipStream_t
#endif
#ifndef cudaEvent_t
#define cudaEvent_t hipEvent_t
#endif
#elif defined(__CUDACC__) || defined(OASISKV_GGML_INCLUDE_CUDA)
#include <cuda_runtime_api.h>
#else
struct CUstream_st;
struct CUevent_st;
typedef struct CUstream_st* cudaStream_t;
typedef struct CUevent_st*  cudaEvent_t;
#endif

namespace oasiskv {

// Principled architecture-aware hot-slab window auto-sizing (multiple of 256).
// Matches Python `oasiskv.head_allocation.auto_window_size` exactly:
//   W* = clamp(round_256(2048 * (L_full / 10)^0.35 * (r_full / 0.25)^0.25), min_w, max_w)
// where r_full = n_full_layers / n_total_layers.
// Examples: Qwen3.5-9B (8/32) -> 2048, Qwen3.6-35B-A3B (10/40) -> 2048,
//           Qwen3.8-27B (16/64) -> 2304, Qwen3-8B (36/36) -> 4096, Llama-3-70B (80/80) -> 4096.
inline int32_t oasiskv_auto_window_size(
    int32_t n_full_layers,
    int32_t n_total_layers,
    int32_t min_w = 2048,
    int32_t max_w = 4096
) noexcept {
    if (min_w <= 0) min_w = 256;
    if (max_w < min_w) max_w = min_w;
    if (n_full_layers <= 0 || n_total_layers <= 0) {
        return min_w;
    }
    if (n_full_layers > n_total_layers) {
        n_full_layers = n_total_layers;
    }
    const double r_full = static_cast<double>(n_full_layers) / static_cast<double>(n_total_layers);
    const double raw = 2048.0 *
                       std::pow(static_cast<double>(n_full_layers) / 10.0, 0.35) *
                       std::pow(r_full / 0.25, 0.25);
    const int64_t rounded = static_cast<int64_t>(std::floor(raw / 256.0 + 0.5)) * 256;
    if (rounded < static_cast<int64_t>(min_w)) return min_w;
    if (rounded > static_cast<int64_t>(max_w)) return max_w;
    return static_cast<int32_t>(rounded);
}

enum class OasisGgmlDType : int32_t {
    F16  = 0,  // GGML_TYPE_F16  (__half, 2 bytes) — default for ggml_flash_attn_ext hot slab
    BF16 = 1,  // GGML_TYPE_BF16 (__nv_bfloat16, 2 bytes)
    F32  = 2,  // GGML_TYPE_F32  (float, 4 bytes) — native llama.cpp Q/K/V input dtype
};

enum class OasisGgmlLayout : int32_t {
    // GGML contiguous FA layout: ne = [D, W*B, H_kv, 1] <=> C row-major [H_kv, W, B, D]
    GGML_HND = 0,
    // Traditional llama_kv_cache layout: ne = [D, H_kv, W*B, 1] <=> C row-major [W, B, H_kv, D]
    GGML_NHD = 1,
};

enum class OasisGgmlGqaReduce : int32_t {
    MAX  = 0,  // max over G = H_q / H_kv query heads per KV head (default)
    MEAN = 1,  // mean over G query heads per KV head
};

enum class OasisIndexMode : int32_t {
    QUEST_INT8  = 0,  // Shrunk-Box INT8 Quest index (2*D + 8 B/block)
    SPHERE_INT4 = 1,  // Fused SphereIndex INT4 WHT + FP16 (r_rope, r_nope) radii (D/2 + 8 B/block)
};

enum class OasisHostQuantMode : int32_t {
    INT8     = 0,  // Per-token symmetric INT8 host KV (D bytes/token + FP32 scale)
    WHT_INT4 = 1,  // Per-token randomized WHT + symmetric INT4 host KV (D/2 bytes/token + FP32 scale)
};

enum class OasisGgmlStatus : int32_t {
    OK               = 0,
    INVALID_ARGUMENT = -1,
    OUT_OF_RANGE     = -2,
    NOT_INITIALIZED  = -3,
    CUDA_ERROR       = -4,
};

struct OasisGgmlConfig {
    int32_t n_full_layers  = 10;      // Full-attention layers only (GDN/SWA/Conv stay native)
    int32_t n_head_q       = 16;      // Query heads H_q (must be divisible by n_head_kv)
    int32_t n_head_kv      = 2;       // KV heads H_kv
    int32_t head_dim       = 256;     // Head dimension D (SphereIndex/WHT-INT4: {64, 128, 192, 256, 320, 512})
    int32_t block_size     = 16;      // Logical block size B (tokens per block)
    int32_t sink_blocks    = 4;       // Always-resident sink blocks [0, sink_blocks)
    int32_t sparse_blocks  = 112;     // Dynamic retrieved sparse slots per head (<= 2048)
    int32_t local_blocks   = 12;      // Local window (local_blocks - 1 ring + 1 open tail)
    int32_t max_seq_len    = 262144;  // Maximum logical sequence length (tokens)
    int32_t transfer_cap_c = 4;       // Max blocks admitted per KV head per decode step (<= 64)
    float   quest_alpha    = 0.25f;   // Shrunk-Box Quest alpha in [0, 1] (0.25 for D=256/NoPE, 1.0 for D=128)
    OasisIndexMode     index_mode  = OasisIndexMode::QUEST_INT8;  // Index mode (Quest INT8 or SphereIndex INT4 WHT)
    OasisHostQuantMode host_quant  = OasisHostQuantMode::INT8;    // Host pinned KV compression (INT8 or WHT_INT4)
    float              sphere_beta = 0.10f;  // SphereIndex radius weight beta >= 0
    int32_t            rope_dim    = -1;     // RoPE dim in [0, head_dim]; < 0 auto-defaults to head_dim
    uint64_t           wht_seed    = 2026ULL;// Deterministic SplitMix64 seed for SphereIndex +/-1 WHT signs
    OasisGgmlDType     kv_dtype    = OasisGgmlDType::F16;  // Hot-slab storage dtype (F16 or BF16)
    OasisGgmlLayout    layout      = OasisGgmlLayout::GGML_HND;
    OasisGgmlGqaReduce gqa_reduce  = OasisGgmlGqaReduce::MAX;
    // Block-boundary induction-head co-fetch: propagate each eligible block's score one hop
    // to eligible successor `b + 1` (1 ULP below `b`) during lookahead selection.
    bool               successor_cofetch = true;
    int32_t device_id      = 0;       // CUDA device index
    bool    enable_mask    = true;    // Maintain FP16 [W*B, mask_n_q_pad, mask_heads, 1] attention mask
    int32_t mask_n_q_pad   = 1;       // Mask ne[1] rows (1 for single-token decode — avoids 64x padding waste)
    int32_t n_relative_extent = 0;    // Optional indexed relative-position bias extent (e.g. 1024 for Inkling 2; 0 = disabled)

    // Optional 2-group head-aware W_h (local-only ring skip):
    // - `layer_retrieval_head_masks`: empty => ~0ULL (all KV heads retrieval, 100% default behavior, shared ne[2]=1 mask).
    //   When non-empty, length must equal `n_full_layers`; bit `h` = 1 marks KV head `h` as retrieval,
    //   bit `h` = 0 marks KV head `h` as local-only (skips index scoring, Top-K eviction, host gather & decode offload;
    //   uses per-head ne[2]=H_q mask).
    // - `local_only_window`: token ring budget for local-only heads (0 = use `local_blocks * block_size`).
    std::vector<uint64_t> layer_retrieval_head_masks;
    int32_t               local_only_window = 0;

    // Optional shared-KV tail layer mapping (e.g. Gemma 4 E2B/E4B, Gemma 3n):
    // - Empty => every layer owns its host KV cold pool and GPU block index.
    // - Non-empty => length must equal `n_full_layers`.
    //   * `layer_kv_source[l] == l`: layer `l` owns its host cold pool & block index.
    //   * `0 <= layer_kv_source[l] < l` (pointing to an owner): layer `l` aliases
    //     the owner's host cold pool & block index while maintaining its own GPU hot slab
    //     and independent sparse top-k selection driven by its own query tensor.
    // - Stream ordering contract: within each forward step, the owner layer (`src`) and its
    //   dependent shared layers (`l > src`) must execute on the same CUDA `main_stream` (with
    //   owner before dependents), or be externally synchronized between owner and dependent calls.
    std::vector<int32_t>  layer_kv_source;

    // Optional caller-owned GPU hot-slab pointers (length == n_full_layers when set).
    // Used by `OasisGgmlMultiSlotPool` so all slots' hot slabs live contiguously along
    // `ne[3]` for zero-copy batched `ggml_flash_attn_ext`. When empty, `OasisGgmlPool`
    // allocates and frees its own hot slabs.
    std::vector<void*>    external_hot_k;
    std::vector<void*>    external_hot_v;
    std::vector<void*>    external_attn_mask_f16;
    std::vector<int32_t*> external_hot_rel_pos;

    // Derived geometry helpers
    int32_t kv_source_layer(int32_t l) const noexcept {
        if (layer_kv_source.empty()) {
            return l;
        }
        return (l >= 0 && l < static_cast<int32_t>(layer_kv_source.size())) ? layer_kv_source[static_cast<size_t>(l)] : l;
    }
    bool is_shared_layer(int32_t l) const noexcept {
        return kv_source_layer(l) != l;
    }
    int32_t n_kv_owner_layers() const noexcept {
        if (layer_kv_source.empty()) {
            return n_full_layers;
        }
        int32_t cnt = 0;
        for (int32_t l = 0; l < n_full_layers && l < static_cast<int32_t>(layer_kv_source.size()); ++l) {
            if (layer_kv_source[static_cast<size_t>(l)] == l) {
                ++cnt;
            }
        }
        return cnt;
    }
    bool has_per_head_mask() const noexcept {
        return !layer_retrieval_head_masks.empty();
    }
    int32_t mask_head_count() const noexcept {
        return has_per_head_mask() ? n_head_q : 1;
    }
    int32_t resident_blocks() const noexcept {
        return sink_blocks + sparse_blocks + local_blocks;
    }
    int32_t effective_local_only_blocks() const noexcept {
        if (local_only_window <= 0 || block_size <= 0) {
            return local_blocks;
        }
        int32_t blks = (local_only_window + block_size - 1) / block_size;
        int32_t max_non_sink = resident_blocks() - sink_blocks;
        if (max_non_sink < 1) max_non_sink = 1;
        if (blks < 1) blks = 1;
        if (blks > max_non_sink) blks = max_non_sink;
        return blks;
    }
    int32_t local_slot_start() const noexcept {
        return sink_blocks + sparse_blocks;
    }
    int32_t tail_slot() const noexcept {
        return resident_blocks() - 1;
    }
    int32_t hot_kv_len() const noexcept {
        return resident_blocks() * block_size;
    }
    int32_t max_blocks() const noexcept {
        if (block_size <= 0 || max_seq_len <= 0) {
            return 0;
        }
        const int64_t blks = (static_cast<int64_t>(max_seq_len) + static_cast<int64_t>(block_size) - 1LL) /
                             static_cast<int64_t>(block_size);
        return (blks > INT32_MAX) ? INT32_MAX : static_cast<int32_t>(blks);
    }
    int32_t gqa_group_size() const noexcept {
        return (n_head_kv > 0) ? (n_head_q / n_head_kv) : 0;
    }
    int32_t host_kv_dim() const noexcept {
        return (host_quant == OasisHostQuantMode::WHT_INT4) ? (head_dim / 2) : head_dim;
    }
    int64_t hot_slab_elems() const noexcept {
        return static_cast<int64_t>(n_head_kv) * resident_blocks() * block_size * head_dim;
    }
    int64_t hot_slab_bytes() const noexcept {
        return hot_slab_elems() * 2;  // F16 or BF16 (2 bytes/elem)
    }

    // Element strides in the hot KV slab for offset(h, slot, tok, d) =
    //   h * head_stride + slot * slot_stride + tok * tok_stride + d
    int64_t hot_head_stride() const noexcept {
        if (layout == OasisGgmlLayout::GGML_HND) {
            return static_cast<int64_t>(resident_blocks()) * block_size * head_dim;
        }
        return static_cast<int64_t>(head_dim);
    }
    int64_t hot_slot_stride() const noexcept {
        if (layout == OasisGgmlLayout::GGML_HND) {
            return static_cast<int64_t>(block_size) * head_dim;
        }
        return static_cast<int64_t>(block_size) * n_head_kv * head_dim;
    }
    int64_t hot_tok_stride() const noexcept {
        if (layout == OasisGgmlLayout::GGML_HND) {
            return static_cast<int64_t>(head_dim);
        }
        return static_cast<int64_t>(n_head_kv) * head_dim;
    }
};

// Descriptor exposing the hot KV slab & GQA mask pointers with ggml-compatible
// dimensions and byte strides so llama.cpp can wrap them via zero-copy views.
struct OasisGgmlHotKvView {
    void*    k_data         = nullptr;  // GPU device pointer (F16 or BF16)
    void*    v_data         = nullptr;  // GPU device pointer (F16 or BF16)
    void*    mask_f16_data  = nullptr;  // Optional GPU FP16 mask: ne = [W*B, mask_n_q_pad, mask_heads, 1]
    int32_t* rel_pos_data   = nullptr;  // Optional GPU I32 relative-pos indices: ne = [W*B, 1, 1, 1] (when n_relative_extent > 0)
    int64_t  ne[4]          = {0, 0, 0, 1};  // ggml_flash_attn_ext KV shape: [D, W*B, H_kv, 1]
    size_t   nb[4]          = {0, 0, 0, 0};  // ggml_flash_attn_ext KV byte strides
    int64_t  mask_ne[4]     = {0, 0, 0, 1};  // ggml_flash_attn_ext mask shape: [W*B, mask_n_q_pad, mask_heads, 1]
    size_t   mask_nb[4]     = {0, 0, 0, 0};  // ggml_flash_attn_ext mask byte strides
    int64_t  rel_pos_ne[4]  = {0, 0, 0, 1};  // ggml_flash_attn_ext indexed-bias shape: [W*B, 1, 1, 1]
    size_t   rel_pos_nb[4]  = {0, 0, 0, 0};  // ggml_flash_attn_ext indexed-bias byte strides
    int32_t  logical_seq_len = 0;            // Logical sequence length in host + hot tiers
    int32_t  hot_kv_len      = 0;            // Fixed slab capacity W * B
    OasisGgmlDType  dtype   = OasisGgmlDType::F16;
    OasisGgmlLayout layout  = OasisGgmlLayout::GGML_HND;
};

struct OasisGgmlMemoryFootprint {
    size_t gpu_hot_kv_bytes     = 0;  // Fixed GPU hot slab (K + V across all full layers)
    size_t gpu_index_bytes      = 0;  // GPU INT8 Shrunk-Box Quest index + FP32 scales
    size_t gpu_metadata_bytes   = 0;  // Page tables, LRS, open-tail FP32 extrema, staging, mask, shared scratch
    size_t gpu_total_bytes      = 0;  // Total GPU VRAM across all full layers
    size_t host_pinned_kv_bytes = 0;  // Pinned host INT8 K/V + FP32 per-token scales
};

struct OasisGgmlLayerState {
    // Fixed-shape GPU hot KV slab
    void*    hot_k         = nullptr;  // (H_kv, W, B, D) or (W, B, H_kv, D)
    void*    hot_v         = nullptr;
    void*    attn_mask_f16 = nullptr;  // __half [mask_heads, mask_n_q_pad, W * B] <=> ggml [W*B, mask_n_q_pad, mask_heads, 1]
    int32_t* hot_rel_pos   = nullptr;  // int32_t [W * B] <=> ggml [W*B, 1] (allocated when n_relative_extent > 0)

    // Pinned host INT8 KV tier (host pointers + UVA mapped device pointers)
    int8_t* host_k_i8        = nullptr;  // [H_kv, M, B, D]
    int8_t* host_v_i8        = nullptr;  // [H_kv, M, B, D]
    float*  host_k_scale     = nullptr;  // [H_kv, M, B]
    float*  host_v_scale     = nullptr;  // [H_kv, M, B]
    int8_t* dev_host_k_i8    = nullptr;
    int8_t* dev_host_v_i8    = nullptr;
    float*  dev_host_k_scale = nullptr;
    float*  dev_host_v_scale = nullptr;

    // GPU INT8 Shrunk-Box Quest index (allocated only when index_mode == QUEST_INT8)
    int8_t* idx_k_min       = nullptr;  // [H_kv, M, D]
    int8_t* idx_k_max       = nullptr;  // [H_kv, M, D]
    float*  idx_k_min_scale = nullptr;  // [H_kv, M]
    float*  idx_k_max_scale = nullptr;  // [H_kv, M]

    // GPU exact FP32 open-tail extrema (allocated only when index_mode == QUEST_INT8)
    float* tail_k_min = nullptr;  // [H_kv, D]
    float* tail_k_max = nullptr;  // [H_kv, D]

    // GPU SphereIndex INT4 WHT index (allocated only when index_mode == SPHERE_INT4)
    uint8_t* sphere_packed = nullptr;  // [H_kv, M, D/2]
    float*   sphere_scale  = nullptr;  // [H_kv, M]
    void*    sphere_radii  = nullptr;  // __half [H_kv, M, 2] (r_rope, r_nope)

    // GPU device-side dynamic decode state (enables 100% CUDA-graph-capturable decode)
    int32_t* d_seq_len = nullptr;  // [1] current logical sequence length on device
    int64_t* d_step    = nullptr;  // [1] current lookahead step counter on device

    // GPU head-wise indirection tables & per-step transfer plan
    int32_t*  gpu_to_cpu         = nullptr;  // [H_kv, W], -1 if empty
    int32_t*  cpu_to_gpu         = nullptr;  // [H_kv, M], -1 if not resident
    int64_t*  last_selected_step = nullptr;  // [H_kv, W]
    int32_t*  src_cpu_blocks     = nullptr;  // [H_kv, C]
    int32_t*  dst_gpu_slots      = nullptr;  // [H_kv, C]
    uint8_t*  admit_valid        = nullptr;  // [H_kv, C]
    int32_t*  topk_blocks        = nullptr;  // [H_kv, sparse_blocks]
    uint64_t* admitted_counter   = nullptr;  // [1] cumulative admitted blocks on device

    // Per-layer staging snapshot of q_t (sized for F32: H_q * D * 4 bytes,
    // holds F16, BF16, or F32; protects against ggml compute graph scratch reuse!)
    void* q_staging = nullptr;

    // Async background lookahead sync events
    cudaEvent_t q_ready_event = nullptr;  // main_stream -> bg_stream (q copied + FA done)
    cudaEvent_t ready_event   = nullptr;  // bg_stream -> main_stream (hot slab ready)

    // Host-side sequence tracking (synced lazily from d_seq_len/d_step after CUDA graph replays)
    int32_t  seq_len             = 0;
    int32_t  flushed_blks        = 0;  // Count of full blocks [0, flushed_blks) already flushed & indexed
    int64_t  step                = 0;
    int32_t  kv_source_layer     = -1; // == layer index if owning host/index; else owner layer index (< layer)
    uint64_t retrieval_head_mask = ~0ULL;  // Per-layer 2-group bitmask (bit h = 1 retrieval, 0 local-only)
    bool     lookahead_pending   = false;
    bool     device_state_dirty  = false;
};

// ============================================================================
// OasisGgmlPool — Multi-layer GPU Hot-Slab + Pinned Host INT8 KV Manager
// ============================================================================
// Intended integration with llama.cpp:
//   - Allocate one `OasisGgmlPool` covering ONLY the full-attention layers
//     (`n_full_layers = 10` on Qwen3.6-35B-A3B, `16` on Qwen3.8-27B, `4` on
//     Granite-4.0-H-Small). Map model `il -> oasis_layer_idx` via a small lookup table.
//   - Linear / GDN / Short-Conv / SWA layers stay untouched in `llama_memory_hybrid`.
//   - Decode loop per full-attention layer `l` (llama.cpp F32 activations):
//       1) `pool.wait_layer_ready(l, main_stream)`
//       2) `pool.append_decode_token_f32(l, k_cur, v_cur, pos, main_stream)`
//       3) Run unmodified `ggml_flash_attn_ext(q_cur, hot_k, hot_v, mask_f16)`
//       4) `pool.submit_lookahead_f32(l, q_cur, main_stream)` (runs on `bg_stream`
//          while `main_stream` proceeds to layer `l+1`..`L-1` and the next token!)
// ============================================================================
class OasisGgmlPool {
public:
    OasisGgmlPool();
    ~OasisGgmlPool();

    OasisGgmlPool(const OasisGgmlPool&) = delete;
    OasisGgmlPool& operator=(const OasisGgmlPool&) = delete;
    OasisGgmlPool(OasisGgmlPool&&) = delete;
    OasisGgmlPool& operator=(OasisGgmlPool&&) = delete;

    // Validate config and allocate GPU hot slabs, INT8 Quest indices, pinned host
    // INT8 KV tiers (UVA mapped), background CUDA stream, and sync events.
    OasisGgmlStatus init(const OasisGgmlConfig& cfg);

    // Release all GPU/host allocations and CUDA stream/events. Safe to call repeatedly.
    void destroy();

    // Reset all layers (or a single layer) to empty sequence (seq_len = 0, step = 0).
    OasisGgmlStatus reset_all(cudaStream_t main_stream = nullptr);
    OasisGgmlStatus reset_layer(int32_t layer, cudaStream_t main_stream = nullptr);

    // Truncate all layers (or a single layer) back to logical sequence length `new_seq_len`.
    //   - `new_seq_len <= 0`: equivalent to `reset_all` / `reset_layer`.
    //   - `new_seq_len >= layer.seq_len`: no-op.
    //   - `0 < new_seq_len < layer.seq_len`: preserves exact host KV history & GPU index
    //     for `[0 .. new_seq_len)`, re-seeds GPU hot slab & page tables, recomputes open-tail
    //     extrema, and refreshes the GQA attention mask (works in both UVA and non-UVA modes).
    OasisGgmlStatus truncate_all(int32_t new_seq_len, cudaStream_t main_stream = nullptr);
    OasisGgmlStatus truncate_layer(int32_t layer, int32_t new_seq_len, cudaStream_t main_stream = nullptr);

    // Clone full state (or prefix `[0 .. max_copy_len)`) from another compatible `OasisGgmlPool`.
    // Used by parallel slots `seq_cp` (e.g., sharing a cached system prompt across slots).
    OasisGgmlStatus copy_from(
        OasisGgmlPool& src,
        int32_t max_copy_len = -1,
        cudaStream_t main_stream = nullptr
    );

    // Export / import compact compressed `OKVS1` binary snapshot of the entire pool
    // (compressed host KV + scales + compressed GPU index + exact open-tail block + CRC32).
    OasisGgmlStatus export_state_size(size_t* out_size, cudaStream_t main_stream = nullptr);
    OasisGgmlStatus export_state_into(
        uint8_t* out_buf,
        size_t out_cap,
        size_t* out_written,
        cudaStream_t main_stream = nullptr
    );
    OasisGgmlStatus export_state(std::vector<uint8_t>& out_bytes, cudaStream_t main_stream = nullptr);
    OasisGgmlStatus import_state(const uint8_t* data, size_t size, cudaStream_t main_stream = nullptr);

    // Full prefill for `layer` from GPU prompt tensors `k_dev`, `v_dev` of length
    // `prompt_len` tokens (in `cfg.kv_dtype`). Resets layer state first.
    // `input_layout`:
    //   - `GGML_HND`: [H_kv, prompt_len, D]
    //   - `GGML_NHD`: [prompt_len, H_kv, D] (llama.cpp standard prefill layout)
    OasisGgmlStatus prefill_layer(
        int32_t layer,
        const void* k_dev,
        const void* v_dev,
        int32_t prompt_len,
        OasisGgmlLayout input_layout,
        cudaStream_t main_stream = nullptr
    );

    // Full prefill directly from llama.cpp native FP32 `k_dev`/`v_dev` (converts to hot-slab dtype in-kernel).
    OasisGgmlStatus prefill_layer_f32(
        int32_t layer,
        const float* k_dev,
        const float* v_dev,
        int32_t prompt_len,
        OasisGgmlLayout input_layout,
        cudaStream_t main_stream = nullptr
    );

    // Streaming chunked prefill for `layer` (matches llama.cpp `ubatch` prompt eval).
    // Appends `n_tokens` starting at `start_pos` (must equal current `layer.seq_len`).
    OasisGgmlStatus append_prefill_chunk(
        int32_t layer,
        const void* k_dev,
        const void* v_dev,
        int32_t start_pos,
        int32_t n_tokens,
        OasisGgmlLayout input_layout,
        cudaStream_t main_stream = nullptr
    );

    // Streaming chunked prefill directly from llama.cpp native FP32 `k_dev`/`v_dev`.
    OasisGgmlStatus append_prefill_chunk_f32(
        int32_t layer,
        const float* k_dev,
        const float* v_dev,
        int32_t start_pos,
        int32_t n_tokens,
        OasisGgmlLayout input_layout,
        cudaStream_t main_stream = nullptr
    );

    // Lazily allocate/grow a single reusable 1-layer GPU prefill scratch pair
    // `[H_kv, cap_tokens, D]` (in `cfg.kv_dtype`, GGML_HND) shared across all layers.
    // `cap_tokens` is rounded up to a multiple of 256.
    OasisGgmlStatus ensure_prefill_scratch(
        int32_t min_tokens,
        void** out_k,
        void** out_v,
        int32_t* out_cap_tokens = nullptr
    );

    // Free the shared 1-layer GPU prefill scratch pair (e.g., on transition to decode or clear).
    void release_prefill_scratch(cudaStream_t stream = nullptr);

    bool has_prefill_scratch() const noexcept {
        return prefill_scratch_k_ != nullptr || prefill_scratch_v_ != nullptr;
    }

    // Exact chunked-prefill materialization for `layer`:
    //   - `[0 .. full_blks*B)`          : dequantize pinned host INT8 UVA -> `cfg.kv_dtype`
    //   - `[full_blks*B .. start_pos)`  : copy unsealed open-tail tokens from `hot_k`/`hot_v`
    //   - `[start_pos .. start_pos+n)`  : convert `k_cur_dev`/`v_cur_dev` (FP32) -> `cfg.kv_dtype`
    //   - `[start_pos+n .. total_kv_len)`: zero padding
    // Writes contiguous GGML_HND `[H_kv, total_kv_len, D]` into `dst_k_dev` and `dst_v_dev`.
    OasisGgmlStatus prefill_materialize_layer_f32(
        int32_t layer,
        const float* k_cur_dev,
        const float* v_cur_dev,
        int32_t start_pos,
        int32_t n_tokens,
        int32_t total_kv_len,
        OasisGgmlLayout input_layout,
        void* dst_k_dev,
        void* dst_v_dev,
        cudaStream_t main_stream = nullptr
    );

    // Explicit 1-launch block-boundary transition:
    //   1) Waits on any pending background lookahead for `layer`
    //   2) Quantizes & flushes previous open block -> pinned host INT8 KV
    //   3) Copies previous tail block -> local ring slot (if prev_blk >= sink_blocks)
    //   4) Zeros new tail slot
    //   5) Seals exact FP32 tail extrema -> GPU INT8 Quest index (strict outward rounding)
    //   6) Rebinds `gpu_to_cpu` / `cpu_to_gpu` in place
    OasisGgmlStatus begin_new_block(
        int32_t layer,
        int32_t new_blk,
        cudaStream_t main_stream = nullptr
    );

    // Append one decoded token `(k_new, v_new)` of shape `[H_kv, D]` (in `cfg.kv_dtype`)
    // at logical position `pos` (`pos == layer.seq_len`).
    OasisGgmlStatus append_decode_token(
        int32_t layer,
        const void* k_new_dev,
        const void* v_new_dev,
        int32_t pos,
        cudaStream_t main_stream = nullptr
    );

    // Append one decoded token directly from llama.cpp native FP32 `k_new_dev`/`v_new_dev`
    // (updates exact FP32 open-tail extrema and casts to F16/BF16 hot slab in one kernel).
    OasisGgmlStatus append_decode_token_f32(
        int32_t layer,
        const float* k_new_dev,
        const float* v_new_dev,
        int32_t pos,
        cudaStream_t main_stream = nullptr
    );

    // Enqueue asynchronous Shrunk-Box Quest scoring -> fused Radix Top-K + Delta Select +
    // Capped LRS Eviction + Rebind -> zero-copy UVA INT8->F16/BF16 gather -> GQA mask refresh
    // on `bg_stream`. Safe to call back-to-back without an intervening `wait_layer_ready`.
    // `q_dev`: GPU pointer to `[H_q, D]` in `cfg.kv_dtype`.
    // `cap_override`: if >= 0, overrides `cfg.transfer_cap_c` (clamped to 64) for this call
    //                 (e.g., high-cap sparse priming after prompt prefill).
    OasisGgmlStatus submit_lookahead(
        int32_t layer,
        const void* q_dev,
        cudaStream_t main_stream = nullptr,
        int32_t cap_override = -1
    );

    // Asynchronous lookahead directly from llama.cpp native FP32 `q_dev` (`[H_q, D]` float).
    OasisGgmlStatus submit_lookahead_f32(
        int32_t layer,
        const float* q_dev,
        cudaStream_t main_stream = nullptr,
        int32_t cap_override = -1
    );

    // CUDA-graph-capturable single-token decode entry points (requires use_uva_ == true).
    // Fixed kernel topology with zero host branches/syncs; reads and updates device-side
    // `d_seq_len` and `d_step` directly on GPU across arbitrary block boundaries.
    OasisGgmlStatus append_decode_token_graph(
        int32_t layer,
        const void* k_new_dev,
        const void* v_new_dev,
        cudaStream_t main_stream = nullptr
    );
    OasisGgmlStatus append_decode_token_graph_f32(
        int32_t layer,
        const float* k_new_dev,
        const float* v_new_dev,
        cudaStream_t main_stream = nullptr
    );
    OasisGgmlStatus submit_lookahead_graph(
        int32_t layer,
        const void* q_dev,
        cudaStream_t main_stream = nullptr,
        int32_t cap_override = -1
    );
    OasisGgmlStatus submit_lookahead_graph_f32(
        int32_t layer,
        const float* q_dev,
        cudaStream_t main_stream = nullptr,
        int32_t cap_override = -1
    );

    // Join any pending eager/prefill lookahead events onto `main_stream` BEFORE
    // `cudaStreamBeginCapture` or `cudaGraphLaunch` so replayed graphs never race.
    OasisGgmlStatus join_all_pending_to_stream(cudaStream_t main_stream);

    // Join forked `bg_stream_` back into `main_stream` BEFORE `cudaStreamEndCapture`
    // so captured CUDA graphs (including chunked graphs) have zero unjoined streams.
    OasisGgmlStatus join_bg_in_capture(cudaStream_t main_stream);

    // Mark all layers' device-side seq_len/step dirty before launching a cached CUDA graph replay
    // (since graph replay advances d_seq_len/d_step on GPU without invoking host C++ entry points).
    void mark_device_state_dirty() noexcept {
        for (auto& st : layers_) {
            st.device_state_dirty = true;
        }
    }

    // Synchronize host-side `seq_len`/`step` mirrors from device scalars after CUDA graph replays.
    OasisGgmlStatus sync_host_state(cudaStream_t main_stream = nullptr);

    // Non-blocking GPU stream join: makes `main_stream` wait until any pending
    // background lookahead on `layer` has completed before reading `hot_k`/`hot_v`.
    OasisGgmlStatus wait_layer_ready(
        int32_t layer,
        cudaStream_t main_stream = nullptr
    );

    // Synchronize the background stream with the host (for profiling/tests/teardown).
    OasisGgmlStatus sync_background();

    // Return zero-copy GPU pointers and ggml-compatible tensor metadata for `layer`.
    OasisGgmlStatus get_hot_kv_ptrs(
        int32_t layer,
        OasisGgmlHotKvView* out_view
    ) const;

    // Diagnostics & introspection
    bool is_initialized() const noexcept { return initialized_; }
    bool is_using_uva() const noexcept { return use_uva_; }
    bool has_pending_lookahead() const noexcept;
    bool has_bg_forked_in_capture() const noexcept {
        return bg_capture_stream_.load(std::memory_order_acquire) != kNoCaptureStream;
    }
    bool has_bg_forked_in_capture(cudaStream_t main_stream) const noexcept {
        return bg_capture_stream_.load(std::memory_order_acquire) == reinterpret_cast<uintptr_t>(main_stream);
    }
    const float* wht_signs_dev() const noexcept { return d_wht_signs_; }
    const OasisGgmlConfig& config() const noexcept { return cfg_; }
    bool is_shared_layer(int32_t layer) const noexcept { return cfg_.is_shared_layer(layer); }
    int32_t kv_source_layer(int32_t layer) const noexcept { return cfg_.kv_source_layer(layer); }
    const OasisGgmlLayerState& layer_state(int32_t layer) const { return layers_[static_cast<size_t>(layer)]; }
    cudaStream_t background_stream() const noexcept { return bg_stream_; }
    OasisGgmlMemoryFootprint memory_footprint() const noexcept;
    const std::string& last_error() const noexcept { return last_error_; }

    // Set/update per-layer 2-group retrieval KV-head bitmask (bit h = 1 retrieval, 0 local-only).
    // Synchronizes any pending background lookahead before updating.
    OasisGgmlStatus set_layer_retrieval_head_mask(int32_t layer, uint64_t mask);

    // Deterministic +/-1.0f WHT sign vector generator (SplitMix64 seeded with `seed`).
    static void generate_wht_signs(int32_t head_dim, uint64_t seed, std::vector<float>& out);

    // Low-level standalone scorer entry points (for unit tests & verification).
    // `score_layer_index*` dispatches to Quest INT8 or SphereIndex INT4 per `cfg_.index_mode`.
    OasisGgmlStatus score_layer_index(
        int32_t layer,
        const void* q_dev,
        float* scores_out_dev,
        cudaStream_t stream = nullptr
    );
    OasisGgmlStatus score_layer_index_f32(
        int32_t layer,
        const float* q_dev,
        float* scores_out_dev,
        cudaStream_t stream = nullptr
    );
    // Backwards-compatible aliases (work for Quest INT8; also dispatch cleanly via score_layer_index).
    OasisGgmlStatus score_layer_quest_int8(
        int32_t layer,
        const void* q_dev,
        float* scores_out_dev,
        cudaStream_t stream = nullptr
    );
    OasisGgmlStatus score_layer_quest_int8_f32(
        int32_t layer,
        const float* q_dev,
        float* scores_out_dev,
        cudaStream_t stream = nullptr
    );

    // Standalone Top-K + Delta Select + Capped LRS Eviction + Rebind from caller-supplied
    // `[H_kv, M]` FP32 scores (for deterministic unit testing of ties, NaN, +Inf, -Inf, non-pow2 K).
    OasisGgmlStatus run_delta_select_from_scores(
        int32_t layer,
        const float* scores_dev,
        int32_t elig_start,
        int32_t elig_end,
        int64_t step,
        cudaStream_t stream = nullptr
    );

    // Static analytical VRAM/RAM estimator (usable before `init()`).
    static OasisGgmlMemoryFootprint estimate_memory_footprint(const OasisGgmlConfig& cfg) noexcept;

private:
    friend class OasisGgmlMultiSlotPool;
    OasisGgmlStatus set_cuda_error(int cuda_err, const char* context);
    OasisGgmlStatus validate_layer(int32_t layer) const;
    OasisGgmlStatus sync_layer_host_state_if_dirty(int32_t layer, cudaStream_t stream);
    OasisGgmlStatus refresh_mask(int32_t layer, cudaStream_t stream);
    OasisGgmlStatus refresh_mask_dynamic(int32_t layer, cudaStream_t stream);

    OasisGgmlStatus append_prefill_chunk_impl(
        int32_t layer,
        const void* k_dev,
        const void* v_dev,
        OasisGgmlDType input_dtype,
        int32_t start_pos,
        int32_t n_tokens,
        OasisGgmlLayout input_layout,
        cudaStream_t main_stream
    );
    OasisGgmlStatus append_decode_token_impl(
        int32_t layer,
        const void* k_new_dev,
        const void* v_new_dev,
        OasisGgmlDType input_dtype,
        int32_t pos,
        cudaStream_t main_stream
    );
    OasisGgmlStatus append_decode_token_graph_impl(
        int32_t layer,
        const void* k_new_dev,
        const void* v_new_dev,
        OasisGgmlDType input_dtype,
        cudaStream_t main_stream
    );
    OasisGgmlStatus score_layer_index_impl(
        int32_t layer,
        const void* q_dev,
        OasisGgmlDType q_dtype,
        float* scores_out_dev,
        const int32_t* d_seq_len_ptr,
        cudaStream_t stream
    );
    OasisGgmlStatus submit_lookahead_impl(
        int32_t layer,
        const void* q_dev,
        OasisGgmlDType q_dtype,
        cudaStream_t main_stream,
        int32_t cap_override
    );
    OasisGgmlStatus submit_lookahead_graph_impl(
        int32_t layer,
        const void* q_dev,
        OasisGgmlDType q_dtype,
        cudaStream_t main_stream,
        int32_t cap_override
    );

    OasisGgmlConfig cfg_{};
    bool initialized_          = false;
    bool use_uva_              = true;
    bool owns_hot_slabs_       = true;
    static constexpr uintptr_t kNoCaptureStream = ~static_cast<uintptr_t>(0);
    std::atomic<uintptr_t> bg_capture_stream_{kNoCaptureStream};
    int32_t prefill_tile_blocks_ = 0;
    cudaStream_t bg_stream_           = nullptr;
    cudaEvent_t  capture_join_event_  = nullptr;  // bg_stream -> main_stream join before cudaStreamEndCapture
    float*       d_wht_signs_         = nullptr;  // [D] deterministic +/-1.0f WHT signs (SPHERE_INT4 only)
    float*       shared_scores_scratch_ = nullptr;  // [H_kv, M] shared across layers on bg_stream
    void*   prefill_scratch_k_          = nullptr;  // Lazily allocated 1-layer shared prefill scratch K
    void*   prefill_scratch_v_          = nullptr;  // Lazily allocated 1-layer shared prefill scratch V
    int32_t prefill_scratch_cap_tokens_ = 0;        // Capacity in tokens (multiple of 256)

    static constexpr int32_t kNonUvaRingSlots = 2;

    // Non-UVA async double-buffered pinned-staging fallback (allocated only when use_uva_ == false)
    cudaStream_t bg_copy_stream_                           = nullptr;
    cudaEvent_t  stage_plan_ready_event_[kNonUvaRingSlots] = {nullptr, nullptr};
    cudaEvent_t  stage_slot_done_event_[kNonUvaRingSlots]  = {nullptr, nullptr};
    int32_t      non_uva_ring_idx_                         = 0;

    int8_t*  stage_gather_k_i8_[kNonUvaRingSlots]     = {nullptr, nullptr};  // GPU [H_kv * 64, B * HK_DIM]
    int8_t*  stage_gather_v_i8_[kNonUvaRingSlots]     = {nullptr, nullptr};  // GPU [H_kv * 64, B * HK_DIM]
    float*   stage_gather_k_scale_[kNonUvaRingSlots]  = {nullptr, nullptr};  // GPU [H_kv * 64, B]
    float*   stage_gather_v_scale_[kNonUvaRingSlots]  = {nullptr, nullptr};  // GPU [H_kv * 64, B]
    int32_t* stage_gather_h_[kNonUvaRingSlots]        = {nullptr, nullptr};  // GPU [H_kv * 64]
    int32_t* stage_gather_dst_slot_[kNonUvaRingSlots] = {nullptr, nullptr};  // GPU [H_kv * 64]
    int8_t*  stage_host_k_i8_[kNonUvaRingSlots]       = {nullptr, nullptr};  // Pinned host [H_kv * 64, B * HK_DIM]
    int8_t*  stage_host_v_i8_[kNonUvaRingSlots]       = {nullptr, nullptr};  // Pinned host [H_kv * 64, B * HK_DIM]
    float*   stage_host_k_scale_[kNonUvaRingSlots]    = {nullptr, nullptr};  // Pinned host [H_kv * 64, B]
    float*   stage_host_v_scale_[kNonUvaRingSlots]    = {nullptr, nullptr};  // Pinned host [H_kv * 64, B]
    int32_t* stage_host_h_[kNonUvaRingSlots]          = {nullptr, nullptr};  // Pinned host [H_kv * 64]
    int32_t* stage_host_dst_slot_[kNonUvaRingSlots]   = {nullptr, nullptr};  // Pinned host [H_kv * 64]
    int32_t* stage_plan_host_src_[kNonUvaRingSlots]   = {nullptr, nullptr};  // Pinned host [H_kv * 64]
    int32_t* stage_plan_host_dst_[kNonUvaRingSlots]   = {nullptr, nullptr};  // Pinned host [H_kv * 64]
    uint8_t* stage_plan_host_valid_[kNonUvaRingSlots] = {nullptr, nullptr};  // Pinned host [H_kv * 64]
    void*    non_uva_pack_tracker_                    = nullptr;             // Pool-owned callback payload tracker

    int8_t*  stage_flush_k_i8_      = nullptr;  // GPU [H_kv, B * D]
    int8_t*  stage_flush_v_i8_      = nullptr;  // GPU [H_kv, B * D]
    float*   stage_flush_k_scale_   = nullptr;  // GPU [H_kv, B]
    float*   stage_flush_v_scale_   = nullptr;  // GPU [H_kv, B]

    int8_t*  stage_tile_k_i8_       = nullptr;  // GPU [H_kv, prefill_tile_blocks_, B * D]
    int8_t*  stage_tile_v_i8_       = nullptr;  // GPU [H_kv, prefill_tile_blocks_, B * D]
    float*   stage_tile_k_scale_    = nullptr;  // GPU [H_kv, prefill_tile_blocks_, B]
    float*   stage_tile_v_scale_    = nullptr;  // GPU [H_kv, prefill_tile_blocks_, B]

    std::vector<OasisGgmlLayerState> layers_;
    std::string last_error_;
};

// ============================================================================
// OasisGgmlMultiSlotPool — Parallel-Slot Wrapper (`-np >= 1` / `n_seq_max >= 1`)
// ============================================================================
// Manages `n_slots` independent `OasisGgmlPool` sequences backed by contiguous
// per-layer stacked hot slabs (`ne = [D, W*B, H_kv, n_slots]`, mask
// `[W*B, mask_n_q_pad, mask_heads, n_slots]`, optional rel_pos `[W*B, n_slots]`).
//
// - `n_slots == 1`: zero extra allocations; delegates straight to `slots_[0]`
//   with full CUDA-graph capture/replay parity.
// - `n_slots > 1`: `slots_[0]` is initialized eagerly; `slots_[1..n_slots-1]`
//   are lazily allocated on first touch (`ensure_slot(s)`) so idle slots consume
//   zero pinned host KV RAM and zero GPU index VRAM.
// - Contiguous active decode slot runs `[s0..s0+B_dec)` feed directly into
//   unmodified `ggml_flash_attn_ext` via zero-copy `ne[3]` views; non-contiguous
//   subsets (e.g., `{0, 2}`) gather asynchronously into a single shared 1-layer
//   scratch buffer.
// ============================================================================
class OasisGgmlMultiSlotPool {
public:
    static constexpr int32_t kMaxSlots = 256;

    OasisGgmlMultiSlotPool();
    ~OasisGgmlMultiSlotPool();

    OasisGgmlMultiSlotPool(const OasisGgmlMultiSlotPool&) = delete;
    OasisGgmlMultiSlotPool& operator=(const OasisGgmlMultiSlotPool&) = delete;
    OasisGgmlMultiSlotPool(OasisGgmlMultiSlotPool&&) = delete;
    OasisGgmlMultiSlotPool& operator=(OasisGgmlMultiSlotPool&&) = delete;

    OasisGgmlStatus init(const OasisGgmlConfig& cfg, int32_t n_slots);
    void destroy();

    // Ensure slot `slot_id` is initialized (no-op if already active).
    OasisGgmlStatus ensure_slot(int32_t slot_id);
    bool is_slot_allocated(int32_t slot_id) const noexcept;
    int32_t allocated_slot_count() const noexcept;

    // Reset / truncate / clone slots
    OasisGgmlStatus reset_all(cudaStream_t main_stream = nullptr);
    OasisGgmlStatus reset_slot(int32_t slot_id, cudaStream_t main_stream = nullptr);
    OasisGgmlStatus truncate_slot(int32_t slot_id, int32_t new_seq_len, cudaStream_t main_stream = nullptr);
    OasisGgmlStatus copy_slot(
        int32_t src_slot,
        int32_t dst_slot,
        int32_t max_copy_len = -1,
        cudaStream_t main_stream = nullptr
    );

    // Per-slot OKVS1 export/import
    OasisGgmlStatus export_slot_state_size(int32_t slot_id, size_t* out_size, cudaStream_t main_stream = nullptr);
    OasisGgmlStatus export_slot_state_into(
        int32_t slot_id,
        uint8_t* out_buf,
        size_t out_cap,
        size_t* out_written,
        cudaStream_t main_stream = nullptr
    );
    OasisGgmlStatus export_slot_state(
        int32_t slot_id,
        std::vector<uint8_t>& out_bytes,
        cudaStream_t main_stream = nullptr
    );
    OasisGgmlStatus import_slot_state(
        int32_t slot_id,
        const uint8_t* data,
        size_t size,
        cudaStream_t main_stream = nullptr
    );

    // Shared 1-layer prefill scratch (reused across all slots and layers)
    OasisGgmlStatus ensure_prefill_scratch(
        int32_t min_tokens,
        void** out_k,
        void** out_v,
        int32_t* out_cap_tokens = nullptr
    );
    void release_prefill_scratch(cudaStream_t stream = nullptr);
    bool has_prefill_scratch() const noexcept;

    // Shared 1-layer decode gather scratch (lazily allocated for non-contiguous active slot subsets)
    OasisGgmlStatus ensure_decode_gather(
        void** out_k,
        void** out_v,
        void** out_mask,
        int32_t** out_rel_pos,
        size_t* out_kv_bytes,
        size_t* out_mask_bytes,
        size_t* out_rel_pos_bytes
    );

    // Shared 1-layer sparse verify scratch ([W + K_pad] per active slot, for MTP / speculative verify)
    static constexpr int32_t kMaxVerifyTokens = 32;
    OasisGgmlStatus ensure_verify_scratch(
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
    );
    void release_verify_scratch(cudaStream_t stream = nullptr);
    bool has_verify_scratch() const noexcept { return verify_k_ != nullptr; }

    // Sparse target-verify prepare & commit for B_seq equal-length sequences of K tokens each.
    // `k_cur_dev`/`v_cur_dev`: F32 GGML_NHD [D, H_kv, K * B_seq] (nullptr on shared-KV alias layers).
    // `q_cur_dev`: F32 GGML_NHD [D, H_q, K * B_seq].
    OasisGgmlStatus verify_prepare_batch_f32(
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
        cudaStream_t main_stream = nullptr
    );
    OasisGgmlStatus verify_commit_batch_f32(
        int32_t layer,
        const int32_t* slot_ids,
        const int32_t* start_positions,
        int32_t n_batch_slots,
        int32_t verify_tokens_per_seq,
        const float* q_cur_dev,
        const float* k_cur_dev,
        const float* v_cur_dev,
        cudaStream_t main_stream = nullptr,
        int32_t cap_override = -1
    );

    // Single-slot chunked prefill materialize & commit
    OasisGgmlStatus prefill_materialize_slot_f32(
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
        cudaStream_t main_stream = nullptr
    );
    OasisGgmlStatus append_prefill_chunk_slot_f32(
        int32_t slot_id,
        int32_t layer,
        const float* k_dev,
        const float* v_dev,
        int32_t start_pos,
        int32_t n_tokens,
        OasisGgmlLayout input_layout,
        cudaStream_t main_stream = nullptr
    );
    OasisGgmlStatus submit_lookahead_slot_f32(
        int32_t slot_id,
        int32_t layer,
        const float* q_dev,
        cudaStream_t main_stream = nullptr,
        int32_t cap_override = -1
    );

    // Batched multi-slot decode (1 token per distinct slot_id in `slot_ids[0..n_tokens)`)
    // If `gather_k != nullptr`, also asynchronously gathers active slots' hot slabs/masks/rel_pos
    // into `gather_k`/`gather_v`/`gather_mask`/`gather_rel_pos` in batch order `[0..n_tokens)`.
    OasisGgmlStatus decode_append_batch_f32(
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
        cudaStream_t main_stream = nullptr
    );
    OasisGgmlStatus decode_lookahead_batch_f32(
        int32_t layer,
        const int32_t* slot_ids,
        int32_t n_tokens,
        const float* q_cur_dev,
        cudaStream_t main_stream = nullptr,
        int32_t cap_override = -1
    );

    // Synchronization & CUDA-graph helpers
    OasisGgmlStatus join_all_pending_to_stream(cudaStream_t main_stream);
    OasisGgmlStatus join_bg_in_capture(cudaStream_t main_stream);
    void mark_device_state_dirty() noexcept;
    OasisGgmlStatus sync_background();
    bool has_pending_lookahead() const noexcept;
    bool has_bg_forked_in_capture() const noexcept;

    // Stacked hot-slab view (`ne[3] = n_slots`, `mask_ne[3] = n_slots`, `rel_pos_ne[1] = n_slots`)
    OasisGgmlStatus get_hot_kv_ptrs(int32_t layer, OasisGgmlHotKvView* out_view) const;

    // Accessors
    bool is_initialized() const noexcept { return initialized_; }
    bool is_using_uva() const noexcept { return initialized_ && slots_[0] && slots_[0]->is_using_uva(); }
    int32_t n_slots() const noexcept { return n_slots_; }
    const OasisGgmlConfig& config() const noexcept { return cfg_; }
    OasisGgmlPool* slot_pool(int32_t slot_id) noexcept {
        return (slot_id >= 0 && slot_id < n_slots_) ? slots_[static_cast<size_t>(slot_id)].get() : nullptr;
    }
    const OasisGgmlPool* slot_pool(int32_t slot_id) const noexcept {
        return (slot_id >= 0 && slot_id < n_slots_) ? slots_[static_cast<size_t>(slot_id)].get() : nullptr;
    }
    const std::string& last_error() const noexcept { return last_error_; }

    static OasisGgmlMemoryFootprint estimate_memory_footprint(
        const OasisGgmlConfig& cfg,
        int32_t n_slots
    ) noexcept;

private:
    OasisGgmlStatus set_cuda_error(int cuda_err, const char* context);
    OasisGgmlStatus validate_slot(int32_t slot_id) const;
    size_t hot_slab_slice_bytes() const noexcept;
    size_t mask_slice_bytes() const noexcept;
    size_t rel_pos_slice_bytes() const noexcept;

    OasisGgmlConfig cfg_{};
    int32_t n_slots_ = 0;
    bool initialized_ = false;

    // Contiguous per-layer stacked GPU buffers (allocated only when n_slots_ > 1)
    std::vector<void*>    stacked_hot_k_;
    std::vector<void*>    stacked_hot_v_;
    std::vector<void*>    stacked_mask_;
    std::vector<int32_t*> stacked_rel_pos_;

    // Lazily allocated 1-layer decode gather scratch (for non-contiguous multi-slot batches)
    void*    decode_gather_k_       = nullptr;
    void*    decode_gather_v_       = nullptr;
    void*    decode_gather_mask_    = nullptr;
    int32_t* decode_gather_rel_pos_ = nullptr;

    // Lazily allocated 1-layer sparse verify scratch (for MTP / speculative target-verify batches)
    void*    verify_k_       = nullptr;
    void*    verify_v_       = nullptr;
    void*    verify_mask_    = nullptr;
    int32_t* verify_rel_pos_ = nullptr;
    size_t   verify_kv_bytes_      = 0;
    size_t   verify_mask_bytes_    = 0;
    size_t   verify_rel_pos_bytes_ = 0;
    int32_t  verify_cap_kv_len_    = 0;
    int32_t  verify_cap_k_         = 0;
    int32_t  verify_cap_slots_     = 0;
    // Per-owner-layer K-token staging for Shared-KV alias layers during verify (empty when no shared layers)
    std::vector<void*> verify_owner_k_;
    std::vector<void*> verify_owner_v_;
    std::vector<bool>  layer_has_aliases_;

    std::vector<std::unique_ptr<OasisGgmlPool>> slots_;
    std::string last_error_;
};

}  // namespace oasiskv
