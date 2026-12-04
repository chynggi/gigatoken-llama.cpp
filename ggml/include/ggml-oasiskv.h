#pragma once

// ============================================================================
// ggml-oasiskv.h — Pure C/C++17 ABI bridge between libllama and a GPU backend
// ============================================================================
// Retrieved dynamically via ggml_backend_reg_get_proc_address(reg, "ggml_backend_oasiskv_get_api")
// so libllama has zero link-time dependency on any GPU backend (compatible with CPU-only
// builds, static backend builds, and dynamic backend plugins). Every backend that
// implements OasisKV (CUDA, ROCm/HIP and Apple Metal today; Vulkan later) exports the same
// symbol. The legacy CUDA-only name "ggml_cuda_oasiskv_get_api" is still exported by
// ggml-cuda as an alias for one release.

#include "ggml.h"
#include "ggml-backend.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Sentinel stored in ggml_custom_op_params::n_tasks and ggml_oasiskv_op_desc::magic
// to identify OasisKV GPU-only custom ops without colliding with CPU custom ops.
#define GGML_OASISKV_CUSTOM_MAGIC      0x4F415349  // 'OASI'
#define GGML_OASISKV_MAX_BATCH_SLOTS   256         // matches LLAMA_MAX_SEQ
#define GGML_OASISKV_MAX_VERIFY_TOKENS 32          // max K = 1 + n_draft tokens per sequence on sparse verify path
#define GGML_OASISKV_API_VERSION       8u          // bump on any ggml_oasiskv_api / struct layout change

enum ggml_oasiskv_op_kind {
    GGML_OASISKV_OP_DECODE_APPEND        = 1,  // wait_layer_ready + append decode token(s) directly into stacked hot_k/v/mask/rel_pos
    GGML_OASISKV_OP_DECODE_LOOKAHEAD     = 2,  // submit_lookahead_f32 for active decode slot(s)
    GGML_OASISKV_OP_PREFILL_MATERIALIZE  = 3,  // materialize exact [0..start_pos) from host INT8/WHT-INT4/tail + cur_kv into shared scratch K/V for slot_id
    GGML_OASISKV_OP_PREFILL_MASK         = 4,  // build shared ne[2]=1 causal FP16 mask [total_kv_len, n_tokens, 1, 1]
    GGML_OASISKV_OP_PREFILL_COMMIT       = 5,  // append_prefill_chunk_f32 + high-cap submit_lookahead_f32(q_last_tok) for slot_id
    GGML_OASISKV_OP_PREFILL_REL_POS      = 6,  // build I32 indexed relative-position matrix [total_kv_len, n_tokens]
    GGML_OASISKV_OP_DECODE_APPEND_GATHER = 7,  // decode append + gather non-contiguous active slots into 1-layer decode_gather scratch
    GGML_OASISKV_OP_VERIFY_PREPARE       = 8,  // wait_layer_ready + assemble 1-layer [W + K_pad] sparse verify K/V/causal-mask/rel_pos
    GGML_OASISKV_OP_VERIFY_COMMIT        = 9,  // append K verify tokens per active slot + launch 1 lookahead on q_cur[K-1]
};

// Host-side per-ubatch dynamic parameters updated in llm_graph_input::set_input()
// before graph execution, allowing llama.cpp graph reuse across decode steps.
struct ggml_oasiskv_step_state {
    int32_t start_pos;
    int32_t n_tokens;
    int32_t slot_id;               // active slot for single-slot prefill or single-token decode
    bool    causal;
    int32_t n_decode_slots;        // active decode or verify slot count (1..GGML_OASISKV_MAX_BATCH_SLOTS)
    int32_t verify_tokens_per_seq; // 0 for decode/prefill; K in [2..GGML_OASISKV_MAX_VERIFY_TOKENS] for verify
    int32_t decode_slot_ids[GGML_OASISKV_MAX_BATCH_SLOTS];
    int32_t decode_positions[GGML_OASISKV_MAX_BATCH_SLOTS];
};

struct ggml_oasiskv_api;

// Per-layer, per-op descriptor passed via ggml_custom_op_params::userdata.
// Owned by llama_kv_cache for the lifetime of the cache.
struct ggml_oasiskv_op_desc {
    uint32_t magic;
    int32_t  op_kind;
    int32_t  device_id;
    int32_t  oasis_layer;
    const struct ggml_oasiskv_api * owner_api;
    ggml_backend_dev_t              owner_dev;
    void *   pool;
    const struct ggml_oasiskv_step_state * step;
};

enum ggml_oasiskv_index_mode {
    GGML_OASISKV_INDEX_QUEST_INT8  = 0,
    GGML_OASISKV_INDEX_SPHERE_INT4 = 1,
};

enum ggml_oasiskv_host_quant {
    GGML_OASISKV_HOST_QUANT_INT8     = 0,
    GGML_OASISKV_HOST_QUANT_WHT_INT4 = 1,
};

struct ggml_oasiskv_config {
    int32_t n_full_layers;
    int32_t n_slots;      // parallel sequence slots (-np / n_seq_max, 1..256)
    int32_t n_head_q;
    int32_t n_head_kv;
    int32_t head_dim;
    int32_t block_size;
    int32_t sink_blocks;
    int32_t sparse_blocks;
    int32_t local_blocks;
    int32_t max_seq_len;
    int32_t transfer_cap_c;
    float   quest_alpha;
    int32_t index_mode;   // enum ggml_oasiskv_index_mode (0 = quest, 1 = sphere)
    int32_t host_quant;   // enum ggml_oasiskv_host_quant (0 = int8, 1 = wht_int4)
    float   sphere_beta;  // SphereIndex radius weight beta >= 0 (default: 0.10)
    int32_t rope_dim;     // RoPE dimension in [0, head_dim]
    int32_t n_relative_extent;  // Optional indexed relative-position extent (e.g. 1024 for Inkling 2; 0 = disabled)
    enum ggml_type kv_type;  // GGML_TYPE_F16 or GGML_TYPE_BF16
    int32_t device_id;
    const int32_t * layer_kv_source;  // Optional length n_full_layers (NULL => all layers own their KV)
    int32_t         n_layer_kv_source;
};

struct ggml_oasiskv_hot_view {
    void *  k_data;
    void *  v_data;
    void *  mask_f16_data;
    void *  rel_pos_data;
    int64_t ne[4];       // [D, W*B, H_kv, n_slots]
    size_t  nb[4];
    int64_t mask_ne[4];  // [W*B, 1, 1, n_slots] (shared) or [W*B, 1, H_q, n_slots] (per-head)
    size_t  mask_nb[4];
    size_t  k_bytes;        // total bytes across all n_slots
    size_t  v_bytes;        // total bytes across all n_slots
    size_t  mask_bytes;     // total bytes across all n_slots
    size_t  rel_pos_bytes;  // total bytes across all n_slots
    int32_t hot_kv_len;
    int32_t n_slots;
};

struct ggml_oasiskv_footprint {
    size_t gpu_hot_kv_bytes;
    size_t gpu_index_bytes;
    size_t gpu_metadata_bytes;
    size_t gpu_total_bytes;
    size_t host_pinned_kv_bytes;
};

struct ggml_oasiskv_api {
    uint32_t version;

    // Resolve the backend-local device index (CUDA/ROCm ordinal, ...) from a ggml_backend_dev_t;
    // returns -1 if `dev` does not belong to this backend or does not support OasisKV.
    int32_t (* dev_get_index)(ggml_backend_dev_t dev);

    // Analytical memory estimator (safe to call without allocating).
    void (* estimate_footprint)(const struct ggml_oasiskv_config * cfg, struct ggml_oasiskv_footprint * out_fp);

    // Create / destroy an OasisGgmlMultiSlotPool handle. On failure returns NULL and copies error into err_buf.
    void * (* pool_create)(const struct ggml_oasiskv_config * cfg, char * err_buf, size_t err_buf_size);
    void   (* pool_destroy)(void * pool);

    // Synchronize background lookahead stream and reset, truncate, or clone slots.
    bool (* pool_reset_all)(void * pool, char * err_buf, size_t err_buf_size);
    bool (* pool_reset_slot)(void * pool, int32_t slot_id, char * err_buf, size_t err_buf_size);
    bool (* pool_truncate_slot)(void * pool, int32_t slot_id, int32_t new_seq_len, char * err_buf, size_t err_buf_size);
    bool (* pool_copy_slot)(void * pool, int32_t src_slot, int32_t dst_slot, int32_t max_copy_len, char * err_buf, size_t err_buf_size);
    bool (* pool_sync_bg)(void * pool);

    // Query zero-copy GPU pointers and ggml shapes for layer (stacked across n_slots along ne[3]).
    bool (* pool_get_view)(void * pool, int32_t oasis_layer, struct ggml_oasiskv_hot_view * out_view);

    // Lazily allocate/grow the single shared 1-layer GPU prefill scratch pair on this pool's device.
    bool (* pool_ensure_prefill_scratch)(
        void * pool, int32_t min_tokens,
        void ** out_k, void ** out_v, size_t * out_bytes, int32_t * out_cap_tokens,
        char * err_buf, size_t err_buf_size);

    // Release the shared 1-layer GPU prefill scratch pair.
    void (* pool_release_prefill_scratch)(void * pool);

    // Lazily allocate the shared 1-layer GPU decode gather scratch for non-contiguous active slots.
    bool (* pool_ensure_decode_gather)(
        void * pool,
        void ** out_k, void ** out_v, void ** out_mask, void ** out_rel_pos,
        size_t * out_kv_bytes, size_t * out_mask_bytes, size_t * out_rel_pos_bytes,
        char * err_buf, size_t err_buf_size);

    // Lazily allocate/grow the shared 1-layer GPU sparse verify scratch ([W + K_pad] per active slot)
    // for MTP / speculative target-verify batches.
    bool (* pool_ensure_verify_scratch)(
        void * pool,
        int32_t n_batch_slots,
        int32_t verify_tokens_per_seq,
        void ** out_k, void ** out_v, void ** out_mask, void ** out_rel_pos,
        size_t * out_kv_bytes, size_t * out_mask_bytes, size_t * out_rel_pos_bytes,
        int32_t * out_kv_len,
        char * err_buf, size_t err_buf_size);

    // Release the shared 1-layer GPU sparse verify scratch.
    void (* pool_release_verify_scratch)(void * pool);

    // Per-slot compressed OKVS1 export / import.
    // On export, allocates *out_data (caller must release via state_free).
    bool (* state_export_slot_size)(void * pool, int32_t slot_id, size_t * out_size, char * err_buf, size_t err_buf_size);
    bool (* state_export_slot)(void * pool, int32_t slot_id, uint8_t ** out_data, size_t * out_size, char * err_buf, size_t err_buf_size);
    void (* state_free)(uint8_t * data);
    bool (* state_import_slot)(void * pool, int32_t slot_id, const uint8_t * data, size_t size, char * err_buf, size_t err_buf_size);

    // Wrap an existing non-owned device pointer as a ggml_backend_buffer_t on `device_id`.
    // Freeing the returned buffer via ggml_backend_buffer_free does NOT free dev_ptr.
    ggml_backend_buffer_t (* wrap_dev_ptr)(int32_t device_id, void * dev_ptr, size_t size);

    // Abort-guard callback placed in ggml_custom_op_params::fun in case the CPU backend ever invokes it.
    ggml_custom_op_t cpu_abort_guard;
};

typedef const struct ggml_oasiskv_api * (* ggml_backend_oasiskv_get_api_t)(void);
typedef ggml_backend_oasiskv_get_api_t ggml_cuda_oasiskv_get_api_t;  // deprecated alias (API v6)

#ifdef __cplusplus
}
#endif
