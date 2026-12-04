// ============================================================================
// OasisKV Metal Standalone Core (Apple Silicon, unified memory)
// ============================================================================
// C++17 API mirroring `../oasiskv_ggml.h` (CUDA) for llama.cpp's ggml-metal backend.
//
// Memory model: every buffer (hot slab, page tables, Quest / SphereIndex index, cold
// INT8 / WHT-INT4 KV) is one `MTLStorageModeShared` MTLBuffer. The GPU reads cold KV
// directly (no staging, no host callbacks), so the CUDA UVA path is the only path.
//
// Pointers: all `void*` / `float*` data pointers passed to this API are CPU addresses
// inside a registered shared MTLBuffer: either allocated with `oasis_metal_alloc_shared`
// or belonging to an MTLBuffer registered with `oasis_metal_register_buffer` (e.g. a
// ggml-metal buffer). Interior pointers are fine; the core resolves (MTLBuffer, offset).
//
// Command encoding: every GPU-side entry point takes an optional `cmd_buf`
// (`id<MTLCommandBuffer>` bridged to `void*`). When non-null, the work is encoded into
// one serial compute encoder on that command buffer and the CALLER commits it. Caller scopes
// are per thread: concurrent threads may encode into distinct command buffers, but a call
// nested inside another call's scope on the same thread must pass the same buffer (or null,
// which inherits it); a mismatch fails with INVALID_ARGUMENT. When null outside any scope,
// work is appended to a process-wide deferred command buffer that is committed by
// `synchronize()` (or implicitly by operations that touch state on the CPU:
// reset / truncate / copy / export / import / layer_view). Operations that touch CPU
// state require that previously encoded caller command buffers have completed.
//
// Hot slab dtype: FP16 only (no bfloat on Apple5 / Mac2). kv_dtype is kept in the
// config so OKVS1 snapshots stay wire-compatible with the CUDA build (kv_dtype = 0).
//
// On non-Apple hosts this header still compiles (opaque `void*` handles); the
// implementation can be built against the bundled CPU MSL emulator for testing.
// ============================================================================
#ifndef OASISKV_GGML_METAL_H
#define OASISKV_GGML_METAL_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace oasiskv {

enum class OasisMetalDType : int32_t {
    F16  = 0,  // hot slab storage (the only supported hot dtype on Metal)
    BF16 = 1,  // rejected by validate (kept for OKVS1 enum compatibility)
    F32  = 2,  // input dtype for *_f32 entry points
};

enum class OasisMetalLayout : int32_t {
    GGML_HND = 0,  // ne = [D, W*B, H_kv, 1] <=> row-major [H_kv, W, B, D]
    GGML_NHD = 1,  // ne = [D, H_kv, W*B, 1] <=> row-major [W, B, H_kv, D]
};

enum class OasisMetalGqaReduce : int32_t {
    MAX  = 0,
    MEAN = 1,
};

enum class OasisMetalIndexMode : int32_t {
    QUEST_INT8  = 0,  // Shrunk-Box INT8 Quest index (2*D + 8 B/block)
    SPHERE_INT4 = 1,  // SphereIndex INT4 WHT + FP16 (r_rope, r_nope) radii (D/2 + 8 B/block)
};

enum class OasisMetalHostQuant : int32_t {
    INT8     = 0,  // cold KV: D bytes/token + FP32 scale
    WHT_INT4 = 1,  // cold KV: D/2 bytes/token + FP32 scale (randomized WHT)
};

enum class OasisMetalStatus : int32_t {
    OK               = 0,
    INVALID_ARGUMENT = -1,
    OUT_OF_RANGE     = -2,
    NOT_INITIALIZED  = -3,
    METAL_ERROR      = -4,
};

const char* oasis_metal_status_str(OasisMetalStatus s) noexcept;

struct OasisMetalConfig {
    int32_t n_full_layers  = 10;
    int32_t n_head_q       = 16;
    int32_t n_head_kv      = 2;
    int32_t head_dim       = 256;   // Sphere / WHT-INT4: {64, 128, 192, 256, 320, 512}; Quest+INT8: [16, 2048]
    int32_t block_size     = 16;
    int32_t sink_blocks    = 4;
    int32_t sparse_blocks  = 112;   // <= 1024 on Metal (32 KiB threadgroup memory budget)
    int32_t local_blocks   = 12;
    int32_t max_seq_len    = 262144;
    int32_t transfer_cap_c = 4;     // <= 64
    float   quest_alpha    = 0.25f;
    OasisMetalIndexMode index_mode  = OasisMetalIndexMode::QUEST_INT8;
    OasisMetalHostQuant host_quant  = OasisMetalHostQuant::INT8;
    float               sphere_beta = 0.10f;
    int32_t             rope_dim    = -1;      // -1 => head_dim
    uint64_t            wht_seed    = 2026ULL;
    OasisMetalDType     kv_dtype    = OasisMetalDType::F16;
    OasisMetalLayout    layout      = OasisMetalLayout::GGML_HND;
    OasisMetalGqaReduce gqa_reduce  = OasisMetalGqaReduce::MAX;
    bool                successor_cofetch = true;
    bool    enable_mask       = true;
    int32_t mask_n_q_pad      = 1;
    int32_t n_relative_extent = 0;

    std::vector<uint64_t> layer_retrieval_head_masks;  // empty => all retrieval
    int32_t               local_only_window = 0;
    std::vector<int32_t>  layer_kv_source;             // empty => every layer owns its KV

    // Optional caller-owned hot slab / mask / rel_pos pointers (length n_full_layers),
    // each inside a registered shared MTLBuffer. Used by OasisMetalMultiSlotPool.
    std::vector<void*>    external_hot_k;
    std::vector<void*>    external_hot_v;
    std::vector<void*>    external_attn_mask_f16;
    std::vector<int32_t*> external_hot_rel_pos;

    // Optional path to a prebuilt `oasiskv_metal.metallib` (else env OASISKV_METALLIB,
    // else the build directory metallib, else runtime compile of oasiskv_metal.metal from
    // $OASISKV_METAL_SRC, the oasis_metal_set_library_source() text, or the build directory).
    // When oasis_metal_set_library_source() was called, the build-directory and working-directory
    // metallib / .metal files are never probed.
    std::string metallib_path;

    int32_t kv_source_layer(int32_t l) const noexcept {
        if (layer_kv_source.empty()) return l;
        return (l >= 0 && l < static_cast<int32_t>(layer_kv_source.size())) ? layer_kv_source[static_cast<size_t>(l)] : l;
    }
    bool is_shared_layer(int32_t l) const noexcept { return kv_source_layer(l) != l; }
    int32_t n_kv_owner_layers() const noexcept {
        if (layer_kv_source.empty()) return n_full_layers;
        int32_t cnt = 0;
        for (int32_t l = 0; l < n_full_layers && l < static_cast<int32_t>(layer_kv_source.size()); ++l) {
            if (layer_kv_source[static_cast<size_t>(l)] == l) ++cnt;
        }
        return cnt;
    }
    bool has_per_head_mask() const noexcept { return !layer_retrieval_head_masks.empty(); }
    int32_t mask_head_count() const noexcept { return has_per_head_mask() ? n_head_q : 1; }
    int32_t resident_blocks() const noexcept { return sink_blocks + sparse_blocks + local_blocks; }
    int32_t effective_local_only_blocks() const noexcept {
        if (local_only_window <= 0 || block_size <= 0) return local_blocks;
        int32_t blks = (local_only_window + block_size - 1) / block_size;
        int32_t max_non_sink = resident_blocks() - sink_blocks;
        if (max_non_sink < 1) max_non_sink = 1;
        if (blks < 1) blks = 1;
        if (blks > max_non_sink) blks = max_non_sink;
        return blks;
    }
    int32_t local_slot_start() const noexcept { return sink_blocks + sparse_blocks; }
    int32_t tail_slot() const noexcept { return resident_blocks() - 1; }
    int32_t hot_kv_len() const noexcept { return resident_blocks() * block_size; }
    int32_t max_blocks() const noexcept {
        if (block_size <= 0 || max_seq_len <= 0) return 0;
        const int64_t blks = (static_cast<int64_t>(max_seq_len) + block_size - 1) / block_size;
        return (blks > INT32_MAX) ? INT32_MAX : static_cast<int32_t>(blks);
    }
    int32_t gqa_group_size() const noexcept { return (n_head_kv > 0) ? (n_head_q / n_head_kv) : 0; }
    int32_t host_kv_dim() const noexcept {
        return (host_quant == OasisMetalHostQuant::WHT_INT4) ? (head_dim / 2) : head_dim;
    }
    int64_t hot_slab_elems() const noexcept {
        return static_cast<int64_t>(n_head_kv) * resident_blocks() * block_size * head_dim;
    }
    int64_t hot_slab_bytes() const noexcept { return hot_slab_elems() * 2; }
    int64_t hot_head_stride() const noexcept {
        return (layout == OasisMetalLayout::GGML_HND) ? static_cast<int64_t>(resident_blocks()) * block_size * head_dim
                                                      : static_cast<int64_t>(head_dim);
    }
    int64_t hot_slot_stride() const noexcept {
        return (layout == OasisMetalLayout::GGML_HND) ? static_cast<int64_t>(block_size) * head_dim
                                                      : static_cast<int64_t>(block_size) * n_head_kv * head_dim;
    }
    int64_t hot_tok_stride() const noexcept {
        return (layout == OasisMetalLayout::GGML_HND) ? static_cast<int64_t>(head_dim)
                                                      : static_cast<int64_t>(n_head_kv) * head_dim;
    }
};

// ggml-compatible view of one layer's hot slab (or the stacked multi-slot slab).
struct OasisMetalHotKvView {
    void*    k_data        = nullptr;  // CPU address (shared memory)
    void*    v_data        = nullptr;
    void*    mask_f16_data = nullptr;  // FP16 [W*B, mask_n_q_pad, mask_heads, ne3]
    int32_t* rel_pos_data  = nullptr;  // I32 [W*B, ne3] when n_relative_extent > 0
    void*    k_mtl_buffer  = nullptr;  // id<MTLBuffer> (unretained) + byte offsets for ggml-metal
    void*    v_mtl_buffer  = nullptr;
    void*    mask_mtl_buffer = nullptr;
    void*    rel_pos_mtl_buffer = nullptr;
    size_t   k_offset = 0, v_offset = 0, mask_offset = 0, rel_pos_offset = 0;
    int64_t  ne[4]         = {0, 0, 0, 1};
    size_t   nb[4]         = {0, 0, 0, 0};
    int64_t  mask_ne[4]    = {0, 0, 0, 1};
    size_t   mask_nb[4]    = {0, 0, 0, 0};
    int64_t  rel_pos_ne[4] = {0, 0, 0, 1};
    size_t   rel_pos_nb[4] = {0, 0, 0, 0};
    int32_t  logical_seq_len = 0;
    int32_t  hot_kv_len      = 0;
    OasisMetalDType  dtype   = OasisMetalDType::F16;
    OasisMetalLayout layout  = OasisMetalLayout::GGML_HND;
};

struct OasisMetalFootprint {
    size_t hot_kv_bytes   = 0;  // FP16 hot slabs (K + V, every logical layer)
    size_t index_bytes    = 0;  // Quest INT8 or SphereIndex INT4 index (owner layers)
    size_t metadata_bytes = 0;  // page tables, LRS, transfer plan, mask, rel_pos, tail extrema, scores, signs
    size_t cold_kv_bytes  = 0;  // INT8 / WHT-INT4 cold KV + FP32 per-token scales (owner layers)
    size_t total_bytes    = 0;  // everything above (all unified memory)
};

// Read-only CPU view of one layer's internal state (valid until the next GPU call).
struct OasisMetalLayerView {
    const uint16_t* hot_k = nullptr;      // FP16 bits
    const uint16_t* hot_v = nullptr;
    const uint16_t* mask_f16 = nullptr;
    const int32_t*  rel_pos = nullptr;
    const int32_t*  gpu_to_cpu = nullptr;  // [H_kv, W]
    const int32_t*  cpu_to_gpu = nullptr;  // [H_kv, M]
    const int32_t*  last_selected_step = nullptr;  // [H_kv, W]
    const int32_t*  topk_blocks = nullptr;         // [H_kv, sparse]
    const int32_t*  src_cpu_blocks = nullptr;      // [H_kv, cap]
    const int32_t*  dst_gpu_slots = nullptr;       // [H_kv, cap]
    const uint8_t*  admit_valid = nullptr;         // [H_kv, cap]
    const uint32_t* admitted_counter = nullptr;
    const uint8_t*  cold_k = nullptr;  // [H_kv, M, B, hk_dim] (int8 or packed int4)
    const uint8_t*  cold_v = nullptr;
    const float*    cold_k_scale = nullptr;  // [H_kv, M, B]
    const float*    cold_v_scale = nullptr;
    const int8_t*   idx_k_min = nullptr;     // Quest [H_kv, M, D]
    const int8_t*   idx_k_max = nullptr;
    const float*    idx_k_min_scale = nullptr;  // [H_kv, M]
    const float*    idx_k_max_scale = nullptr;
    const float*    tail_k_min = nullptr;    // Quest owner [H_kv, D]
    const float*    tail_k_max = nullptr;
    const uint8_t*  sphere_packed = nullptr; // [H_kv, M, D/2]
    const float*    sphere_scale = nullptr;  // [H_kv, M]
    const uint16_t* sphere_radii = nullptr;  // [H_kv, M, 2] FP16 bits
    int32_t  seq_len = 0;
    int32_t  flushed_blks = 0;
    int32_t  step = 0;
    int32_t  kv_source_layer = 0;
    uint64_t retrieval_head_mask = ~0ULL;
};

struct OasisMetalDeviceInfo {
    std::string name;
    bool     has_unified_memory = false;
    uint64_t max_threadgroup_memory = 0;
    bool     supports_apple7 = false;
    bool     supports_metal3 = false;
    bool     emulated = false;
};

// ---------------------------------------------------------------------------
// Process-wide device helpers
// ---------------------------------------------------------------------------
// Bind the caller's `id<MTLDevice>` (bridged to void*; e.g. ggml-metal's device) before the
// first allocation / pool init. Returns true if newly bound or already bound to the same
// device; false for null or if the context was already initialized on a different device
// (the default is MTLCreateSystemDefaultDevice()). Caller command buffers and registered
// buffers must belong to this device.
bool  oasis_metal_set_device(void* mtl_device);
// Provide the MSL source of oasiskv_metal.metal (e.g. embedded into the host binary) as a
// runtime-compile fallback when no prebuilt metallib is found. Consulted after $OASISKV_METAL_SRC
// and before the build-directory .metal file. The first non-empty source wins (later calls are
// ignored); call before the first pool init. Returns false for null / empty input.
bool  oasis_metal_set_library_source(const char* msl_source, size_t len);
// Allocate a zero-filled MTLStorageModeShared buffer; returns its CPU address (nullptr on failure).
void* oasis_metal_alloc_shared(size_t bytes);
void  oasis_metal_free_shared(void* ptr);
// Register / unregister an external `id<MTLBuffer>` (bridged to void*) so pointers into its
// contents can be passed to the API. Registration is refcounted: each successful register
// needs one unregister. Returns false for null, non-shared, empty, contents-less or
// other-device buffers (and for a different buffer at an already registered address).
bool  oasis_metal_register_buffer(void* mtl_buffer);
void  oasis_metal_unregister_buffer(void* mtl_buffer);
// Map a CPU pointer inside any allocated / registered buffer to (id<MTLBuffer>, byte offset)
// for zero-copy wrapping (e.g. ggml-metal `wrap_dev_ptr`). The handle is NOT retained: it is
// valid while the buffer stays allocated / registered. Returns false if ptr is unknown.
bool  oasis_metal_resolve_buffer(const void* ptr, void** out_mtl_buffer, size_t* out_offset);
// true if ptr lies inside a buffer allocated by the core itself (oasis_metal_alloc_shared or a
// pool allocation); such buffers need no oasis_metal_register_buffer. False for null / unknown
// pointers and for externally registered buffers.
bool  oasis_metal_is_owned_buffer(const void* ptr);
// Commit + wait for the process-wide deferred command buffer.
OasisMetalStatus oasis_metal_synchronize();
bool  oasis_metal_device_info(OasisMetalDeviceInfo* out);

#if defined(OASIS_METAL_EMULATE)
// CPU-emulator stand-in for `id<MTLBuffer>` (tests only): pass its address as `mtl_buffer`.
struct OasisEmuMtlBuffer {
    void*  contents = nullptr;
    size_t length   = 0;
    bool   shared   = true;     // MTLStorageModeShared
    void*  device   = nullptr;  // null => any device
};
#endif

namespace detail {
// Test hooks (not for production use).
// Opens a caller command-buffer scope for `outer_cmd_buf` on this thread, then tries a nested
// scope for `inner_cmd_buf`; returns the nested scope's status (INVALID_ARGUMENT on mismatch).
OasisMetalStatus debug_nested_scope(void* outer_cmd_buf, void* inner_cmd_buf);
// Make the n-th GPU dispatch from now (1-based, process-wide) fail once with METAL_ERROR; 0 disables.
void debug_fail_nth_dispatch(int32_t n);
}  // namespace detail

struct OasisMetalPoolImpl;
struct OasisMetalMultiSlotImpl;

// ============================================================================
// OasisMetalPool: one sequence slot across all full-attention layers.
// ============================================================================
class OasisMetalPool {
public:
    OasisMetalPool();
    ~OasisMetalPool();
    OasisMetalPool(const OasisMetalPool&) = delete;
    OasisMetalPool& operator=(const OasisMetalPool&) = delete;
    OasisMetalPool(OasisMetalPool&&) = delete;
    OasisMetalPool& operator=(OasisMetalPool&&) = delete;

    OasisMetalStatus init(const OasisMetalConfig& cfg);
    void destroy();

    OasisMetalStatus reset_all(void* cmd_buf = nullptr);
    // reset_layer / truncate_layer act on the layer's whole shared-KV alias group (its KV owner
    // plus every layer sharing that owner's KV), so the group never diverges.
    OasisMetalStatus reset_layer(int32_t layer, void* cmd_buf = nullptr);
    OasisMetalStatus truncate_all(int32_t new_seq_len, void* cmd_buf = nullptr);
    OasisMetalStatus truncate_layer(int32_t layer, int32_t new_seq_len, void* cmd_buf = nullptr);
    OasisMetalStatus copy_from(OasisMetalPool& src, int32_t max_copy_len = -1, void* cmd_buf = nullptr);

    // OKVS1 v2 / v3 snapshots (wire-compatible with the CUDA build, CRC32 protected).
    OasisMetalStatus export_state_size(size_t* out_size);
    OasisMetalStatus export_state_into(uint8_t* out_buf, size_t out_cap, size_t* out_written);
    OasisMetalStatus export_state(std::vector<uint8_t>& out_bytes);
    OasisMetalStatus import_state(const uint8_t* data, size_t size);

    // Prefill. Shared-KV tail layers pass null k/v after their owner committed the chunk.
    OasisMetalStatus append_prefill_chunk_f32(int32_t layer, const float* k, const float* v,
                                              int32_t start_pos, int32_t n_tokens,
                                              OasisMetalLayout input_layout, void* cmd_buf = nullptr);
    OasisMetalStatus append_prefill_chunk(int32_t layer, const void* k_f16, const void* v_f16,
                                          int32_t start_pos, int32_t n_tokens,
                                          OasisMetalLayout input_layout, void* cmd_buf = nullptr);
    OasisMetalStatus prefill_layer_f32(int32_t layer, const float* k, const float* v, int32_t prompt_len,
                                       OasisMetalLayout input_layout, void* cmd_buf = nullptr);

    // Dense chunked-prefill materialization into GGML_HND [H_kv, total_kv_len, D] FP16
    // (call BEFORE append_prefill_chunk_f32 for the same chunk; shared layers pass null k/v).
    OasisMetalStatus materialize_prefill_kv_f32(int32_t layer, const float* k_cur, const float* v_cur,
                                                int32_t start_pos, int32_t n_tokens, int32_t total_kv_len,
                                                OasisMetalLayout input_layout, void* dst_k, void* dst_v,
                                                void* cmd_buf = nullptr);
    OasisMetalStatus prefill_materialize_layer_f32(int32_t layer, const float* k_cur, const float* v_cur,
                                                   int32_t start_pos, int32_t n_tokens, int32_t total_kv_len,
                                                   OasisMetalLayout input_layout, void* dst_k, void* dst_v,
                                                   void* cmd_buf = nullptr) {
        return materialize_prefill_kv_f32(layer, k_cur, v_cur, start_pos, n_tokens, total_kv_len,
                                          input_layout, dst_k, dst_v, cmd_buf);
    }
    // Causal FP16 prefill mask [n_tokens rows, total_kv_len cols] and relative-position matrix.
    OasisMetalStatus build_prefill_mask(int32_t start_pos, int32_t n_tokens, int32_t total_kv_len,
                                        bool causal, void* mask_f16_out, void* cmd_buf = nullptr);
    OasisMetalStatus build_prefill_rel_pos(int32_t start_pos, int32_t n_tokens, int32_t total_kv_len,
                                           int32_t* rel_pos_out, void* cmd_buf = nullptr);

    // Decode. Shared layers pass null k/v after their owner appended the token.
    OasisMetalStatus begin_new_block(int32_t layer, int32_t new_blk, void* cmd_buf = nullptr);
    OasisMetalStatus append_decode_token_f32(int32_t layer, const float* k_new, const float* v_new,
                                             int32_t pos, void* cmd_buf = nullptr);
    OasisMetalStatus append_decode_token(int32_t layer, const void* k_new_f16, const void* v_new_f16,
                                         int32_t pos, void* cmd_buf = nullptr);

    // Lookahead (index score -> radix Top-K + delta select + LRS evict + rebind -> direct
    // cold gather -> mask / rel_pos refresh). Encoded inline: no background queue.
    OasisMetalStatus submit_lookahead_f32(int32_t layer, const float* q, void* cmd_buf = nullptr,
                                          int32_t cap_override = -1);
    OasisMetalStatus submit_lookahead(int32_t layer, const void* q_f16, void* cmd_buf = nullptr,
                                      int32_t cap_override = -1);

    // Low-level test / verification entry points.
    OasisMetalStatus score_layer_index_f32(int32_t layer, const float* q, float* scores_out /* [H_kv, M] */,
                                           void* cmd_buf = nullptr);
    OasisMetalStatus run_delta_select_from_scores(int32_t layer, const float* scores /* [H_kv, M] */,
                                                  int32_t elig_start, int32_t elig_end, int32_t step,
                                                  int32_t cap_override = -1, bool cofetch = false,
                                                  void* cmd_buf = nullptr);

    // Inline lookahead: hot slab is ready once the caller's command buffer runs. No-op.
    OasisMetalStatus wait_layer_ready(int32_t layer, void* cmd_buf = nullptr);
    OasisMetalStatus synchronize();

    OasisMetalStatus ensure_prefill_scratch(int32_t min_tokens, void** out_k, void** out_v,
                                            int32_t* out_cap_tokens = nullptr);
    void release_prefill_scratch();

    OasisMetalStatus get_hot_kv_ptrs(int32_t layer, OasisMetalHotKvView* out_view) const;
    OasisMetalStatus layer_view(int32_t layer, OasisMetalLayerView* out_view);  // synchronizes
    // Applies to the layer's whole shared-KV alias group. Every layer in the group must be empty
    // (seq_len == 0; call reset_layer first). Mixed masks need per-head mask mode at init.
    OasisMetalStatus set_layer_retrieval_head_mask(int32_t layer, uint64_t mask);

    bool is_initialized() const noexcept;
    const OasisMetalConfig& config() const noexcept;
    bool is_shared_layer(int32_t layer) const noexcept;
    int32_t kv_source_layer(int32_t layer) const noexcept;
    int32_t seq_len(int32_t layer) const noexcept;
    const std::string& last_error() const noexcept;

    OasisMetalFootprint memory_footprint() const noexcept;
    static OasisMetalFootprint estimate_memory_footprint(const OasisMetalConfig& cfg) noexcept;
    static void generate_wht_signs(int32_t head_dim, uint64_t seed, std::vector<float>& out);
    static bool validate_config(const OasisMetalConfig& cfg, std::string& err);

private:
    friend class OasisMetalMultiSlotPool;
    std::unique_ptr<OasisMetalPoolImpl> impl_;
    std::string err_fallback_;
};

// ============================================================================
// OasisMetalMultiSlotPool: 1..256 lazily allocated slots; slot hot slabs / masks /
// rel_pos are contiguous slices of one stacked shared buffer per layer (ne[3] = n_slots).
// ============================================================================
class OasisMetalMultiSlotPool {
public:
    static constexpr int32_t kMaxSlots = 256;
    static constexpr int32_t kMaxVerifyTokens = 32;

    OasisMetalMultiSlotPool();
    ~OasisMetalMultiSlotPool();
    OasisMetalMultiSlotPool(const OasisMetalMultiSlotPool&) = delete;
    OasisMetalMultiSlotPool& operator=(const OasisMetalMultiSlotPool&) = delete;
    OasisMetalMultiSlotPool(OasisMetalMultiSlotPool&&) = delete;
    OasisMetalMultiSlotPool& operator=(OasisMetalMultiSlotPool&&) = delete;

    OasisMetalStatus init(const OasisMetalConfig& cfg, int32_t n_slots);
    void destroy();

    OasisMetalStatus ensure_slot(int32_t slot_id);
    bool is_slot_allocated(int32_t slot_id) const noexcept;
    int32_t allocated_slot_count() const noexcept;
    int32_t n_slots() const noexcept;

    OasisMetalStatus reset_all(void* cmd_buf = nullptr);
    OasisMetalStatus reset_slot(int32_t slot_id, void* cmd_buf = nullptr);
    OasisMetalStatus truncate_slot(int32_t slot_id, int32_t new_seq_len, void* cmd_buf = nullptr);
    OasisMetalStatus copy_slot(int32_t src_slot, int32_t dst_slot, int32_t max_copy_len = -1,
                               void* cmd_buf = nullptr);

    OasisMetalStatus export_slot_state_size(int32_t slot_id, size_t* out_size);
    OasisMetalStatus export_slot_state_into(int32_t slot_id, uint8_t* out_buf, size_t out_cap, size_t* out_written);
    OasisMetalStatus export_slot_state(int32_t slot_id, std::vector<uint8_t>& out_bytes);
    OasisMetalStatus import_slot_state(int32_t slot_id, const uint8_t* data, size_t size);

    OasisMetalStatus prefill_materialize_slot_f32(int32_t slot_id, int32_t layer, const float* k_cur,
                                                  const float* v_cur, int32_t start_pos, int32_t n_tokens,
                                                  int32_t total_kv_len, OasisMetalLayout input_layout,
                                                  void* dst_k, void* dst_v, void* cmd_buf = nullptr);
    OasisMetalStatus append_prefill_chunk_slot_f32(int32_t slot_id, int32_t layer, const float* k,
                                                   const float* v, int32_t start_pos, int32_t n_tokens,
                                                   OasisMetalLayout input_layout, void* cmd_buf = nullptr);
    OasisMetalStatus submit_lookahead_slot_f32(int32_t slot_id, int32_t layer, const float* q,
                                               void* cmd_buf = nullptr, int32_t cap_override = -1);

    // Dense chunked-prefill K/V scratch (owned by slot 0's pool; shared by every slot).
    OasisMetalStatus ensure_prefill_scratch(int32_t min_tokens, void** out_k, void** out_v,
                                            int32_t* out_cap_tokens = nullptr);
    void release_prefill_scratch();

    // Shared decode gather scratch (lazily allocated) for non-contiguous active slot subsets.
    OasisMetalStatus ensure_decode_gather(void** out_k, void** out_v, void** out_mask, int32_t** out_rel_pos,
                                          size_t* out_kv_bytes, size_t* out_mask_bytes,
                                          size_t* out_rel_pos_bytes);

    // Shared 1-layer sparse verify scratch (lazily allocated) for MTP / speculative target verify.
    OasisMetalStatus ensure_verify_scratch(int32_t min_slots, int32_t min_tokens_per_seq,
                                           void** out_k, void** out_v, void** out_mask, int32_t** out_rel_pos,
                                           size_t* out_kv_bytes, size_t* out_mask_bytes,
                                           size_t* out_rel_pos_bytes, int32_t* out_n_kv = nullptr);
    void release_verify_scratch();
    bool has_verify_scratch() const noexcept;

    // One token per distinct slot. k/v: [n_tokens, H_kv, D] F32. When gather_k != null, the
    // active slots' hot slabs / masks / rel_pos are copied to gather_* in batch order.
    OasisMetalStatus decode_append_batch_f32(int32_t layer, const int32_t* slot_ids, const int32_t* positions,
                                             int32_t n_tokens, const float* k_cur, const float* v_cur,
                                             void* gather_k, void* gather_v, void* gather_mask,
                                             int32_t* gather_rel_pos, void* cmd_buf = nullptr);
    OasisMetalStatus decode_lookahead_batch_f32(int32_t layer, const int32_t* slot_ids, int32_t n_tokens,
                                                const float* q_cur, void* cmd_buf = nullptr,
                                                int32_t cap_override = -1);

    // Sparse MTP / speculative target-verify:
    //   1) verify_prepare_batch_f32 assembles [hot_kv (W*B), k_cur/v_cur (K), zero pad] into
    //      dst_k/dst_v [n_batch_slots, H_kv, n_kv, D] FP16 plus causal verify mask/rel_pos.
    //   2) verify_commit_batch_f32 appends K tokens per slot into the hot/cold pools and runs
    //      one lookahead using q_cur[b, K-1].
    OasisMetalStatus verify_prepare_batch_f32(int32_t layer, const int32_t* slot_ids, const int32_t* start_positions,
                                              int32_t n_batch_slots, int32_t k_tokens, int32_t n_kv, bool causal,
                                              const float* k_cur, const float* v_cur,
                                              void* dst_k, void* dst_v, void* dst_mask, int32_t* dst_rel_pos,
                                              void* cmd_buf = nullptr);
    OasisMetalStatus verify_commit_batch_f32(int32_t layer, const int32_t* slot_ids, const int32_t* start_positions,
                                             int32_t n_batch_slots, int32_t k_tokens,
                                             const float* q_cur, const float* k_cur, const float* v_cur,
                                             void* cmd_buf = nullptr, int32_t cap_override = -1);

    OasisMetalStatus synchronize();
    OasisMetalStatus get_hot_kv_ptrs(int32_t layer, OasisMetalHotKvView* out_view) const;
    OasisMetalPool* slot(int32_t slot_id) noexcept;

    const OasisMetalConfig& config() const noexcept;
    const std::string& last_error() const noexcept;
    static OasisMetalFootprint estimate_memory_footprint(const OasisMetalConfig& cfg, int32_t n_slots) noexcept;

private:
    std::unique_ptr<OasisMetalMultiSlotImpl> impl_;
    std::string err_fallback_;
};

}  // namespace oasiskv

#endif  // OASISKV_GGML_METAL_H
