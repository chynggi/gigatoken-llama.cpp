#include "oasiskv.cuh"
#include "oasiskv_ggml.h"
#include "ggml-impl.h"
#include "oasiskv_gpu_compat.cuh"  // CUDA / ROCm-HIP runtime + fp16/bf16 headers and missing API maps

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

namespace {

// Active OasisKV pool registry for O(1) CUDA-graph pre-launch / pre-end-capture hooks.
// When OasisKV is unused (g_active_pool_count == 0), hooks return in 1 atomic load with zero mutex overhead.
static std::atomic<int32_t> g_active_pool_count{0};
static std::mutex g_active_pools_mutex;
static std::vector<oasiskv::OasisGgmlMultiSlotPool *> g_active_pools;

static void register_active_pool(oasiskv::OasisGgmlMultiSlotPool * pool) {
    std::lock_guard<std::mutex> lock(g_active_pools_mutex);
    g_active_pools.push_back(pool);
    g_active_pool_count.fetch_add(1, std::memory_order_release);
}

static void unregister_active_pool(oasiskv::OasisGgmlMultiSlotPool * pool) {
    std::lock_guard<std::mutex> lock(g_active_pools_mutex);
    auto it = std::find(g_active_pools.begin(), g_active_pools.end(), pool);
    if (it != g_active_pools.end()) {
        g_active_pools.erase(it);
        g_active_pool_count.fetch_sub(1, std::memory_order_release);
    }
}

// Shared causal FP16 prefill mask builder (ne = [total_kv_len, n_tokens, 1, 1]):
//   Columns [0, start_pos)                  : all prior prefix tokens (valid)
//   Columns [start_pos, start_pos+n_tokens) : current chunk tokens (causal: (j - start_pos) <= r if causal else all)
//   Columns [start_pos+n_tokens, total)     : padding (-INF)
// Grid: (n_tokens), Block: (256)
__global__ void oasiskv_prefill_causal_mask_f16_kernel(
        __half * __restrict__ mask_out,
        int32_t n_tokens,
        int32_t total_kv_len,
        int32_t start_pos,
        int32_t causal) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= n_tokens) {
        return;
    }

    __half * row_out = mask_out + static_cast<int64_t>(r) * total_kv_len;
    const __half h_zero = __float2half(0.0f);
    const __half h_ninf = __float2half(-INFINITY);
    const int32_t end_pos = start_pos + n_tokens;

    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < total_kv_len; j += static_cast<int32_t>(blockDim.x)) {
        const bool valid = (j < start_pos) ||
                           (j < end_pos && (!causal || (j - start_pos) <= r));
        row_out[j] = valid ? h_zero : h_ninf;
    }
}

// Prefill indexed relative-position matrix builder (ne = [total_kv_len, n_tokens], GGML_TYPE_I32):
// Matches llama_kv_cache::set_input_relative_pos for contiguous [0 .. start_pos + n_tokens).
// Grid: (n_tokens), Block: (256)
__global__ void oasiskv_prefill_rel_pos_i32_kernel(
        int32_t * __restrict__ rel_pos_out,
        int32_t n_tokens,
        int32_t total_kv_len,
        int32_t start_pos,
        int32_t extent) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= n_tokens) {
        return;
    }

    int32_t * row_out = rel_pos_out + static_cast<int64_t>(r) * total_kv_len;
    const int32_t q_pos = start_pos + r;
    const int32_t end_pos = start_pos + n_tokens;

    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < total_kv_len; j += static_cast<int32_t>(blockDim.x)) {
        const int32_t dist = (j < end_pos) ? (q_pos - j) : -1;
        row_out[j] = (dist >= 0 && dist < extent) ? dist : extent;
    }
}

static oasiskv::OasisGgmlConfig to_cpp_config(const ggml_oasiskv_config & c) {
    oasiskv::OasisGgmlConfig cfg{};
    cfg.n_full_layers  = c.n_full_layers;
    cfg.n_head_q       = c.n_head_q;
    cfg.n_head_kv      = c.n_head_kv;
    cfg.head_dim       = c.head_dim;
    cfg.block_size     = c.block_size;
    cfg.sink_blocks    = c.sink_blocks;
    cfg.sparse_blocks  = c.sparse_blocks;
    cfg.local_blocks   = c.local_blocks;
    cfg.max_seq_len    = c.max_seq_len;
    cfg.transfer_cap_c = c.transfer_cap_c;
    cfg.quest_alpha    = c.quest_alpha;
    cfg.index_mode     = (c.index_mode == GGML_OASISKV_INDEX_SPHERE_INT4)
                             ? oasiskv::OasisIndexMode::SPHERE_INT4
                             : oasiskv::OasisIndexMode::QUEST_INT8;
    cfg.host_quant     = (c.host_quant == GGML_OASISKV_HOST_QUANT_WHT_INT4)
                             ? oasiskv::OasisHostQuantMode::WHT_INT4
                             : oasiskv::OasisHostQuantMode::INT8;
    cfg.sphere_beta    = c.sphere_beta;
    cfg.rope_dim       = c.rope_dim;
    cfg.n_relative_extent = c.n_relative_extent;
    cfg.kv_dtype       = (c.kv_type == GGML_TYPE_BF16) ? oasiskv::OasisGgmlDType::BF16 : oasiskv::OasisGgmlDType::F16;
    cfg.layout         = oasiskv::OasisGgmlLayout::GGML_HND;
    cfg.gqa_reduce     = oasiskv::OasisGgmlGqaReduce::MAX;
    cfg.device_id      = ggml_cuda_oasiskv_get_physical_device(c.device_id);
    cfg.enable_mask    = true;
    cfg.mask_n_q_pad   = 1;
    if (c.layer_kv_source != nullptr && c.n_layer_kv_source > 0) {
        cfg.layer_kv_source.assign(c.layer_kv_source, c.layer_kv_source + c.n_layer_kv_source);
    }
    return cfg;
}

static void copy_err(char * buf, size_t buf_size, const std::string & msg) {
    if (buf && buf_size > 0) {
        std::snprintf(buf, buf_size, "%s", msg.c_str());
    }
}

static const ggml_oasiskv_op_desc * get_op_desc(const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_CUSTOM) {
        return nullptr;
    }
    ggml_custom_op_params p{};
    std::memcpy(&p, op->op_params, sizeof(p));
    if (p.n_tasks != GGML_OASISKV_CUSTOM_MAGIC || p.userdata == nullptr) {
        return nullptr;
    }
    const auto * desc = static_cast<const ggml_oasiskv_op_desc *>(p.userdata);
    if (desc->magic != GGML_OASISKV_CUSTOM_MAGIC) {
        return nullptr;
    }
    return desc;
}

static void oasiskv_cpu_abort_guard(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED_VARS(dst, ith, nth, userdata);
    GGML_ABORT("OasisKV custom op must execute on CUDA backend, not CPU");
}

static void api_estimate_footprint(const ggml_oasiskv_config * cfg, ggml_oasiskv_footprint * out_fp) {
    if (!cfg || !out_fp) {
        return;
    }
    const int32_t n_slots = std::max<int32_t>(1, cfg->n_slots);
    const auto fp = oasiskv::OasisGgmlMultiSlotPool::estimate_memory_footprint(to_cpp_config(*cfg), n_slots);
    out_fp->gpu_hot_kv_bytes     = fp.gpu_hot_kv_bytes;
    out_fp->gpu_index_bytes      = fp.gpu_index_bytes;
    out_fp->gpu_metadata_bytes   = fp.gpu_metadata_bytes;
    out_fp->gpu_total_bytes      = fp.gpu_total_bytes;
    out_fp->host_pinned_kv_bytes = fp.host_pinned_kv_bytes;
}

static void * api_pool_create(const ggml_oasiskv_config * cfg, char * err_buf, size_t err_buf_size) {
    if (!cfg) {
        copy_err(err_buf, err_buf_size, "null ggml_oasiskv_config");
        return nullptr;
    }
    const int32_t n_slots = std::max<int32_t>(1, cfg->n_slots);
    auto pool = std::make_unique<oasiskv::OasisGgmlMultiSlotPool>();
    const auto st = pool->init(to_cpp_config(*cfg), n_slots);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, pool->last_error());
        return nullptr;
    }
    register_active_pool(pool.get());
    return pool.release();
}

static void api_pool_destroy(void * pool_ptr) {
    if (!pool_ptr) {
        return;
    }
    auto * pool = static_cast<oasiskv::OasisGgmlMultiSlotPool *>(pool_ptr);
    unregister_active_pool(pool);
    pool->destroy();
    delete pool;
}

static bool api_pool_reset_all(void * pool_ptr, char * err_buf, size_t err_buf_size) {
    if (!pool_ptr) {
        return true;
    }
    auto * pool = static_cast<oasiskv::OasisGgmlMultiSlotPool *>(pool_ptr);
    const auto st = pool->reset_all(nullptr);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, pool->last_error());
        return false;
    }
    return true;
}

static bool api_pool_reset_slot(void * pool_ptr, int32_t slot_id, char * err_buf, size_t err_buf_size) {
    if (!pool_ptr) {
        return true;
    }
    auto * pool = static_cast<oasiskv::OasisGgmlMultiSlotPool *>(pool_ptr);
    const auto st = pool->reset_slot(slot_id, nullptr);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, pool->last_error());
        return false;
    }
    return true;
}

static bool api_pool_truncate_slot(void * pool_ptr, int32_t slot_id, int32_t new_seq_len, char * err_buf, size_t err_buf_size) {
    if (!pool_ptr) {
        return true;
    }
    auto * pool = static_cast<oasiskv::OasisGgmlMultiSlotPool *>(pool_ptr);
    const auto st = pool->truncate_slot(slot_id, new_seq_len, nullptr);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, pool->last_error());
        return false;
    }
    return true;
}

static bool api_pool_copy_slot(
        void * pool_ptr, int32_t src_slot, int32_t dst_slot, int32_t max_copy_len,
        char * err_buf, size_t err_buf_size) {
    if (!pool_ptr) {
        return true;
    }
    auto * pool = static_cast<oasiskv::OasisGgmlMultiSlotPool *>(pool_ptr);
    const auto st = pool->copy_slot(src_slot, dst_slot, max_copy_len, nullptr);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, pool->last_error());
        return false;
    }
    return true;
}

static bool api_pool_sync_bg(void * pool_ptr) {
    if (!pool_ptr) {
        return true;
    }
    auto * pool = static_cast<oasiskv::OasisGgmlMultiSlotPool *>(pool_ptr);
    return pool->sync_background() == oasiskv::OasisGgmlStatus::OK;
}

static bool api_pool_get_view(void * pool_ptr, int32_t oasis_layer, ggml_oasiskv_hot_view * out_view) {
    if (!pool_ptr || !out_view) {
        return false;
    }
    auto * pool = static_cast<oasiskv::OasisGgmlMultiSlotPool *>(pool_ptr);
    oasiskv::OasisGgmlHotKvView v{};
    if (pool->get_hot_kv_ptrs(oasis_layer, &v) != oasiskv::OasisGgmlStatus::OK) {
        return false;
    }
    const size_t ns = static_cast<size_t>(std::max<int32_t>(1, pool->n_slots()));
    out_view->k_data        = v.k_data;
    out_view->v_data        = v.v_data;
    out_view->mask_f16_data = v.mask_f16_data;
    out_view->rel_pos_data  = v.rel_pos_data;
    for (int i = 0; i < 4; ++i) {
        out_view->ne[i]      = v.ne[i];
        out_view->nb[i]      = v.nb[i];
        out_view->mask_ne[i] = v.mask_ne[i];
        out_view->mask_nb[i] = v.mask_nb[i];
    }
    out_view->k_bytes       = ns * static_cast<size_t>(pool->config().hot_slab_bytes());
    out_view->v_bytes       = ns * static_cast<size_t>(pool->config().hot_slab_bytes());
    out_view->mask_bytes    = ns * static_cast<size_t>(v.mask_nb[3]);
    out_view->rel_pos_bytes = ns * static_cast<size_t>(v.rel_pos_nb[3]);
    out_view->hot_kv_len    = v.hot_kv_len;
    out_view->n_slots       = pool->n_slots();
    return true;
}

static bool api_pool_ensure_prefill_scratch(
        void * pool_ptr, int32_t min_tokens,
        void ** out_k, void ** out_v, size_t * out_bytes, int32_t * out_cap_tokens,
        char * err_buf, size_t err_buf_size) {
    if (!pool_ptr || !out_k || !out_v) {
        copy_err(err_buf, err_buf_size, "null pool or output pointer");
        return false;
    }
    auto * pool = static_cast<oasiskv::OasisGgmlMultiSlotPool *>(pool_ptr);
    int32_t cap_tokens = 0;
    const auto st = pool->ensure_prefill_scratch(min_tokens, out_k, out_v, &cap_tokens);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, pool->last_error());
        return false;
    }
    if (out_cap_tokens) {
        *out_cap_tokens = cap_tokens;
    }
    if (out_bytes) {
        const auto & cfg = pool->config();
        *out_bytes = static_cast<size_t>(cfg.n_head_kv) * cap_tokens * cfg.head_dim * 2u;
    }
    return true;
}

static void api_pool_release_prefill_scratch(void * pool_ptr) {
    if (!pool_ptr) {
        return;
    }
    auto * pool = static_cast<oasiskv::OasisGgmlMultiSlotPool *>(pool_ptr);
    pool->release_prefill_scratch(nullptr);
}

static bool api_pool_ensure_decode_gather(
        void * pool_ptr,
        void ** out_k, void ** out_v, void ** out_mask, void ** out_rel_pos,
        size_t * out_kv_bytes, size_t * out_mask_bytes, size_t * out_rel_pos_bytes,
        char * err_buf, size_t err_buf_size) {
    if (!pool_ptr || !out_k || !out_v || !out_mask) {
        copy_err(err_buf, err_buf_size, "null pool or output pointer");
        return false;
    }
    auto * pool = static_cast<oasiskv::OasisGgmlMultiSlotPool *>(pool_ptr);
    int32_t * rel_ptr = nullptr;
    const auto st = pool->ensure_decode_gather(
        out_k, out_v, out_mask, &rel_ptr, out_kv_bytes, out_mask_bytes, out_rel_pos_bytes);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, pool->last_error());
        return false;
    }
    if (out_rel_pos) {
        *out_rel_pos = rel_ptr;
    }
    return true;
}

static bool api_pool_ensure_verify_scratch(
        void * pool_ptr,
        int32_t n_batch_slots,
        int32_t verify_tokens_per_seq,
        void ** out_k, void ** out_v, void ** out_mask, void ** out_rel_pos,
        size_t * out_kv_bytes, size_t * out_mask_bytes, size_t * out_rel_pos_bytes,
        int32_t * out_kv_len,
        char * err_buf, size_t err_buf_size) {
    if (!pool_ptr || !out_k || !out_v || !out_mask) {
        copy_err(err_buf, err_buf_size, "null pool or output pointer");
        return false;
    }
    auto * pool = static_cast<oasiskv::OasisGgmlMultiSlotPool *>(pool_ptr);
    int32_t * rel_ptr = nullptr;
    const auto st = pool->ensure_verify_scratch(
        n_batch_slots, verify_tokens_per_seq,
        out_k, out_v, out_mask, &rel_ptr,
        out_kv_bytes, out_mask_bytes, out_rel_pos_bytes, out_kv_len);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, pool->last_error());
        return false;
    }
    if (out_rel_pos) {
        *out_rel_pos = rel_ptr;
    }
    return true;
}

static void api_pool_release_verify_scratch(void * pool_ptr) {
    if (!pool_ptr) {
        return;
    }
    auto * pool = static_cast<oasiskv::OasisGgmlMultiSlotPool *>(pool_ptr);
    pool->release_verify_scratch(nullptr);
}

static bool api_state_export_slot_size(
        void * pool_ptr, int32_t slot_id, size_t * out_size, char * err_buf, size_t err_buf_size) {
    if (!pool_ptr || !out_size) {
        copy_err(err_buf, err_buf_size, "null pool or out_size pointer");
        return false;
    }
    *out_size = 0;
    auto * pool = static_cast<oasiskv::OasisGgmlMultiSlotPool *>(pool_ptr);
    const auto st = pool->export_slot_state_size(slot_id, out_size, nullptr);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, pool->last_error());
        return false;
    }
    return true;
}

static bool api_state_export_slot(
        void * pool_ptr, int32_t slot_id, uint8_t ** out_data, size_t * out_size,
        char * err_buf, size_t err_buf_size) {
    if (!pool_ptr || !out_data || !out_size) {
        copy_err(err_buf, err_buf_size, "null pool or output pointer");
        return false;
    }
    *out_data = nullptr;
    *out_size = 0;
    auto * pool = static_cast<oasiskv::OasisGgmlMultiSlotPool *>(pool_ptr);
    size_t sz = 0;
    auto st = pool->export_slot_state_size(slot_id, &sz, nullptr);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, pool->last_error());
        return false;
    }
    uint8_t * raw = static_cast<uint8_t *>(std::malloc(sz > 0 ? sz : 1));
    if (!raw) {
        copy_err(err_buf, err_buf_size, "malloc failed in OasisKV state_export_slot");
        return false;
    }
    size_t written = 0;
    st = pool->export_slot_state_into(slot_id, raw, sz, &written, nullptr);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        std::free(raw);
        copy_err(err_buf, err_buf_size, pool->last_error());
        return false;
    }
    *out_data = raw;
    *out_size = written;
    return true;
}

static void api_state_free(uint8_t * data) {
    std::free(data);
}

static bool api_state_import_slot(
        void * pool_ptr, int32_t slot_id, const uint8_t * data, size_t size,
        char * err_buf, size_t err_buf_size) {
    if (!pool_ptr || !data) {
        copy_err(err_buf, err_buf_size, "null pool or input buffer");
        return false;
    }
    auto * pool = static_cast<oasiskv::OasisGgmlMultiSlotPool *>(pool_ptr);
    const auto st = pool->import_slot_state(slot_id, data, size, nullptr);
    if (st != oasiskv::OasisGgmlStatus::OK) {
        copy_err(err_buf, err_buf_size, pool->last_error());
        return false;
    }
    return true;
}

static ggml_backend_buffer_t api_wrap_dev_ptr(int32_t device_id, void * dev_ptr, size_t size) {
    return ggml_backend_cuda_buffer_from_ptr(device_id, dev_ptr, size);
}

static int32_t api_dev_get_index(ggml_backend_dev_t dev) {
    return ggml_backend_cuda_dev_get_index(dev);
}

}  // namespace

bool ggml_cuda_oasiskv_is_op(const ggml_tensor * op) {
    const auto * desc = get_op_desc(op);
    return desc != nullptr && desc->owner_api == ggml_cuda_oasiskv_get_api();
}

bool ggml_cuda_oasiskv_supports_op(int device, const ggml_tensor * op) {
    const auto * desc = get_op_desc(op);
    return desc != nullptr && desc->owner_api == ggml_cuda_oasiskv_get_api() && desc->device_id == device;
}

bool ggml_cuda_oasiskv_graph_compatible(const ggml_tensor * op) {
    const auto * desc = get_op_desc(op);
    if (!desc || desc->owner_api != ggml_cuda_oasiskv_get_api() || !desc->pool) {
        return false;
    }
    if (desc->op_kind != GGML_OASISKV_OP_DECODE_APPEND &&
        desc->op_kind != GGML_OASISKV_OP_DECODE_LOOKAHEAD) {
        return false;
    }
    const auto * pool = static_cast<const oasiskv::OasisGgmlMultiSlotPool *>(desc->pool);
    // deliberate: CUDA graph capture is enabled for single-slot (-np 1) pools only;
    // multi-slot (-np > 1) runs eager batched decode so dynamic active-slot sets never race.
    return pool->n_slots() == 1 && pool->is_using_uva();
}

void ggml_cuda_oasiskv_pre_graph_launch(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    if (g_active_pool_count.load(std::memory_order_acquire) == 0 || cgraph == nullptr) {
        return;
    }
    std::vector<oasiskv::OasisGgmlMultiSlotPool *> graph_pools;
    std::vector<oasiskv::OasisGgmlMultiSlotPool *> prefill_pools;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (!ggml_cuda_oasiskv_is_op(node)) {
            continue;
        }
        const auto * desc = get_op_desc(node);
        if (!desc || !desc->pool) {
            continue;
        }
        auto * pool = static_cast<oasiskv::OasisGgmlMultiSlotPool *>(desc->pool);
        if (std::find(graph_pools.begin(), graph_pools.end(), pool) == graph_pools.end()) {
            graph_pools.push_back(pool);
        }
        if (desc->op_kind == GGML_OASISKV_OP_PREFILL_MATERIALIZE &&
            std::find(prefill_pools.begin(), prefill_pools.end(), pool) == prefill_pools.end()) {
            prefill_pools.push_back(pool);
        }
    }
    if (graph_pools.empty()) {
        return;
    }
    const int phys_dev = ggml_cuda_oasiskv_get_physical_device(ctx.device);
    cudaStream_t stream = ctx.stream();
    std::lock_guard<std::mutex> lock(g_active_pools_mutex);
    for (auto * pool : graph_pools) {
        if (!pool) {
            continue;
        }
        if (std::find(g_active_pools.begin(), g_active_pools.end(), pool) == g_active_pools.end()) {
            continue;
        }
        if (pool->config().device_id != phys_dev) {
            continue;
        }
        const bool uses_prefill =
            std::find(prefill_pools.begin(), prefill_pools.end(), pool) != prefill_pools.end();
        if (!uses_prefill && pool->has_prefill_scratch()) {
            pool->release_prefill_scratch(stream);
        }
        if (pool->has_pending_lookahead()) {
            const auto st = pool->join_all_pending_to_stream(stream);
            if (st != oasiskv::OasisGgmlStatus::OK) {
                GGML_ABORT("OasisKV join_all_pending_to_stream failed: %s", pool->last_error().c_str());
            }
        }
        pool->mark_device_state_dirty();
    }
}

void ggml_cuda_oasiskv_pre_end_capture(ggml_backend_cuda_context & ctx) {
    if (g_active_pool_count.load(std::memory_order_acquire) == 0) {
        return;
    }
    const int phys_dev = ggml_cuda_oasiskv_get_physical_device(ctx.device);
    cudaStream_t stream = ctx.stream();
    std::lock_guard<std::mutex> lock(g_active_pools_mutex);
    for (auto * pool : g_active_pools) {
        if (!pool || pool->config().device_id != phys_dev) {
            continue;
        }
        if (pool->n_slots() == 1 && pool->slot_pool(0) && pool->slot_pool(0)->has_bg_forked_in_capture(stream)) {
            const auto st = pool->join_bg_in_capture(stream);
            if (st != oasiskv::OasisGgmlStatus::OK) {
                GGML_ABORT("OasisKV join_bg_in_capture failed: %s", pool->last_error().c_str());
            }
        }
    }
}

void ggml_cuda_oasiskv_compute(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
    const auto * desc = get_op_desc(dst);
    GGML_ASSERT(desc != nullptr);
    GGML_ASSERT(desc->owner_api == ggml_cuda_oasiskv_get_api());
    GGML_ASSERT(desc->owner_dev != nullptr);
    GGML_ASSERT(desc->device_id == ctx.device);
    GGML_ASSERT(desc->pool != nullptr);
    GGML_ASSERT(desc->step != nullptr);

    auto * pool = static_cast<oasiskv::OasisGgmlMultiSlotPool *>(desc->pool);
    const auto & cfg = pool->config();
    const int32_t layer          = desc->oasis_layer;
    const int32_t start_pos      = desc->step->start_pos;
    const int32_t n_tokens       = desc->step->n_tokens;
    const int32_t slot_id        = desc->step->slot_id;
    const bool    causal         = desc->step->causal;
    const int32_t n_decode_slots = desc->step->n_decode_slots;
    cudaStream_t stream = ctx.stream();

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &cap_status));
    const bool is_capturing = (cap_status == cudaStreamCaptureStatusActive);

    auto check_status = [&](oasiskv::OasisGgmlStatus st, const char * op_name) {
        if (st != oasiskv::OasisGgmlStatus::OK) {
            GGML_ABORT("OasisKV %s failed (layer=%d, slot=%d, start_pos=%d, n_tokens=%d, n_decode_slots=%d, status=%d): %s",
                       op_name, layer, slot_id, start_pos, n_tokens, n_decode_slots,
                       static_cast<int>(st), pool->last_error().c_str());
        }
    };

    const bool is_shared = cfg.is_shared_layer(layer);

    switch (desc->op_kind) {
        case GGML_OASISKV_OP_DECODE_APPEND:
        case GGML_OASISKV_OP_DECODE_APPEND_GATHER: {
            // Owning layer: src[1] = k_cur (F32 [D, H_kv, B_dec]), src[2] = v_cur (F32 [D, H_kv, B_dec])
            // Shared layer: src[1] = q_cur, src[2] = src_hot_k (dependency edges; k_ptr = v_ptr = nullptr)
            // src[3] = hot_k (or gather_k), src[4] = hot_v (or gather_v), optional src[5] = hot_rel_pos (or gather_rel_pos)
            const float * k_ptr = nullptr;
            const float * v_ptr = nullptr;
            if (!is_shared) {
                const ggml_tensor * k_cur = dst->src[1];
                const ggml_tensor * v_cur = dst->src[2];
                GGML_ASSERT(k_cur && v_cur);
                GGML_ASSERT(k_cur->type == GGML_TYPE_F32 && v_cur->type == GGML_TYPE_F32);
                GGML_ASSERT(ggml_is_contiguous(k_cur) && ggml_is_contiguous(v_cur));
                k_ptr = static_cast<const float *>(k_cur->data);
                v_ptr = static_cast<const float *>(v_cur->data);
            }

            const bool do_gather = (desc->op_kind == GGML_OASISKV_OP_DECODE_APPEND_GATHER);
            if (is_capturing) {
                GGML_ASSERT(!do_gather && pool->n_slots() == 1 && n_tokens == 1 && slot_id == 0);
                auto * sp0 = pool->slot_pool(0);
                GGML_ASSERT(sp0 != nullptr);
                check_status(sp0->append_decode_token_graph_f32(
                    layer, k_ptr, v_ptr, stream), "append_decode_token_graph_f32");
            } else {
                const int32_t b_dec = (n_decode_slots > 0) ? n_decode_slots : 1;
                GGML_ASSERT(b_dec == n_tokens && b_dec <= pool->n_slots());
                void *    gather_k = do_gather ? dst->src[3]->data : nullptr;
                void *    gather_v = do_gather ? dst->src[4]->data : nullptr;
                void *    gather_m = do_gather ? dst->data : nullptr;
                int32_t * gather_r = (do_gather && cfg.n_relative_extent > 0 && dst->src[5] != nullptr)
                    ? static_cast<int32_t *>(dst->src[5]->data)
                    : nullptr;
                check_status(pool->decode_append_batch_f32(
                    layer,
                    desc->step->decode_slot_ids,
                    desc->step->decode_positions,
                    b_dec,
                    k_ptr,
                    v_ptr,
                    gather_k,
                    gather_v,
                    gather_m,
                    gather_r,
                    stream), "decode_append_batch_f32");
            }
        } break;

        case GGML_OASISKV_OP_DECODE_LOOKAHEAD: {
            // dst aliases attn_out; src[1] = q_cur (F32 [D, H_q, B_dec])
            const ggml_tensor * q_cur = dst->src[1];
            GGML_ASSERT(q_cur && q_cur->type == GGML_TYPE_F32 && ggml_is_contiguous(q_cur));

            if (is_capturing) {
                GGML_ASSERT(pool->n_slots() == 1 && n_tokens == 1 && slot_id == 0);
                auto * sp0 = pool->slot_pool(0);
                GGML_ASSERT(sp0 != nullptr);
                check_status(sp0->submit_lookahead_graph_f32(
                    layer, static_cast<const float *>(q_cur->data), stream), "submit_lookahead_graph_f32");
            } else {
                const int32_t b_dec = (n_decode_slots > 0) ? n_decode_slots : 1;
                GGML_ASSERT(b_dec == n_tokens && b_dec <= pool->n_slots());
                check_status(pool->decode_lookahead_batch_f32(
                    layer,
                    desc->step->decode_slot_ids,
                    b_dec,
                    static_cast<const float *>(q_cur->data),
                    stream), "decode_lookahead_batch_f32");
            }
        } break;

        case GGML_OASISKV_OP_PREFILL_MATERIALIZE: {
            const ggml_tensor * scratch_v = dst->src[1];
            GGML_ASSERT(scratch_v != nullptr);
            GGML_ASSERT(scratch_v->type == dst->type && scratch_v->ne[1] == dst->ne[1]);
            const float * k_ptr = nullptr;
            const float * v_ptr = nullptr;
            if (!is_shared) {
                const ggml_tensor * k_cur = dst->src[2];
                const ggml_tensor * v_cur = dst->src[3];
                GGML_ASSERT(k_cur && v_cur);
                GGML_ASSERT(k_cur->type == GGML_TYPE_F32 && v_cur->type == GGML_TYPE_F32);
                GGML_ASSERT(ggml_is_contiguous(k_cur) && ggml_is_contiguous(v_cur));
                k_ptr = static_cast<const float *>(k_cur->data);
                v_ptr = static_cast<const float *>(v_cur->data);
            }

            const int32_t total_kv_len = static_cast<int32_t>(dst->ne[1]);
            check_status(pool->prefill_materialize_slot_f32(
                slot_id,
                layer,
                k_ptr,
                v_ptr,
                start_pos,
                n_tokens,
                total_kv_len,
                oasiskv::OasisGgmlLayout::GGML_NHD,
                dst->data,
                scratch_v->data,
                stream), "prefill_materialize_slot_f32");
        } break;

        case GGML_OASISKV_OP_PREFILL_MASK: {
            GGML_ASSERT(dst->type == GGML_TYPE_F16 && ggml_is_contiguous(dst));
            const int32_t total_kv_len = static_cast<int32_t>(dst->ne[0]);
            GGML_ASSERT(dst->ne[1] == n_tokens && dst->ne[2] == 1);

            const dim3 grid(static_cast<unsigned int>(n_tokens));
            const dim3 block(256);
            oasiskv_prefill_causal_mask_f16_kernel<<<grid, block, 0, stream>>>(
                static_cast<__half *>(dst->data),
                n_tokens,
                total_kv_len,
                start_pos,
                causal ? 1 : 0);
            CUDA_CHECK(cudaGetLastError());
        } break;

        case GGML_OASISKV_OP_PREFILL_REL_POS: {
            GGML_ASSERT(dst->type == GGML_TYPE_I32 && ggml_is_contiguous(dst));
            const int32_t total_kv_len = static_cast<int32_t>(dst->ne[0]);
            GGML_ASSERT(dst->ne[1] == n_tokens && dst->ne[2] == 1 && dst->ne[3] == 1);
            GGML_ASSERT(cfg.n_relative_extent > 0);

            const dim3 grid(static_cast<unsigned int>(n_tokens));
            const dim3 block(256);
            oasiskv_prefill_rel_pos_i32_kernel<<<grid, block, 0, stream>>>(
                static_cast<int32_t *>(dst->data),
                n_tokens,
                total_kv_len,
                start_pos,
                cfg.n_relative_extent);
            CUDA_CHECK(cudaGetLastError());
        } break;

        case GGML_OASISKV_OP_PREFILL_COMMIT: {
            const ggml_tensor * q_cur = dst->src[1];
            GGML_ASSERT(q_cur != nullptr);
            GGML_ASSERT(q_cur->type == GGML_TYPE_F32 && ggml_is_contiguous(q_cur));
            const float * k_ptr = nullptr;
            const float * v_ptr = nullptr;
            if (!is_shared) {
                const ggml_tensor * k_cur = dst->src[2];
                const ggml_tensor * v_cur = dst->src[3];
                GGML_ASSERT(k_cur && v_cur);
                GGML_ASSERT(k_cur->type == GGML_TYPE_F32 && ggml_is_contiguous(k_cur));
                GGML_ASSERT(v_cur->type == GGML_TYPE_F32 && ggml_is_contiguous(v_cur));
                k_ptr = static_cast<const float *>(k_cur->data);
                v_ptr = static_cast<const float *>(v_cur->data);
            }
            GGML_ASSERT(n_tokens > 0);

            check_status(pool->append_prefill_chunk_slot_f32(
                slot_id,
                layer,
                k_ptr,
                v_ptr,
                start_pos,
                n_tokens,
                oasiskv::OasisGgmlLayout::GGML_NHD,
                stream), "append_prefill_chunk_slot_f32");

            const int32_t prime_cap = (cfg.transfer_cap_c > 0)
                ? std::min<int32_t>(64, cfg.sparse_blocks)
                : 0;
            const float * q_last = static_cast<const float *>(q_cur->data) +
                static_cast<int64_t>(n_tokens - 1) * cfg.n_head_q * cfg.head_dim;
            check_status(pool->submit_lookahead_slot_f32(
                slot_id, layer, q_last, stream, prime_cap), "submit_lookahead_slot_f32(prefill)");
        } break;

        case GGML_OASISKV_OP_VERIFY_PREPARE: {
            // dst = verify_k [D, N_kv, H_kv, B_seq] (F16 or BF16)
            // src[1] = verify_v [D, N_kv, H_kv, B_seq]
            // src[2] = verify_mask [N_kv, K, mask_heads, B_seq] (F16)
            // src[3] = k_cur (or q_cur for shared layer), src[4] = v_cur (or src_hot_k for shared layer)
            // optional src[5] = verify_rel_pos [N_kv, K * B_seq] (I32)
            const ggml_tensor * vv = dst->src[1];
            const ggml_tensor * vm = dst->src[2];
            GGML_ASSERT(vv != nullptr && vm != nullptr);
            GGML_ASSERT(vv->type == dst->type && vm->type == GGML_TYPE_F16);
            GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(vv) && ggml_is_contiguous(vm));
            const int32_t b_seq = (n_decode_slots > 0) ? n_decode_slots : 1;
            const int32_t k_per_seq = desc->step->verify_tokens_per_seq;
            GGML_ASSERT(k_per_seq >= 2 && k_per_seq <= GGML_OASISKV_MAX_VERIFY_TOKENS);
            GGML_ASSERT(b_seq * k_per_seq == n_tokens);
            GGML_ASSERT(vv->ne[1] == dst->ne[1] && vm->ne[0] == dst->ne[1] && vm->ne[1] == k_per_seq);

            const float * k_ptr = nullptr;
            const float * v_ptr = nullptr;
            if (!is_shared) {
                const ggml_tensor * k_cur = dst->src[3];
                const ggml_tensor * v_cur = dst->src[4];
                GGML_ASSERT(k_cur && v_cur);
                GGML_ASSERT(k_cur->type == GGML_TYPE_F32 && v_cur->type == GGML_TYPE_F32);
                GGML_ASSERT(ggml_is_contiguous(k_cur) && ggml_is_contiguous(v_cur));
                k_ptr = static_cast<const float *>(k_cur->data);
                v_ptr = static_cast<const float *>(v_cur->data);
            }
            const int32_t total_kv_len = static_cast<int32_t>(dst->ne[1]);
            int32_t * rel_ptr = nullptr;
            if (cfg.n_relative_extent > 0) {
                const ggml_tensor * vr = dst->src[5];
                GGML_ASSERT(vr != nullptr && vr->type == GGML_TYPE_I32 && ggml_is_contiguous(vr));
                GGML_ASSERT(vr->ne[0] == dst->ne[1] && vr->ne[1] == n_tokens);
                rel_ptr = static_cast<int32_t *>(vr->data);
            }
            check_status(pool->verify_prepare_batch_f32(
                layer,
                desc->step->decode_slot_ids,
                desc->step->decode_positions,
                b_seq,
                k_per_seq,
                total_kv_len,
                causal,
                k_ptr,
                v_ptr,
                dst->data,
                vv->data,
                vm->data,
                rel_ptr,
                stream), "verify_prepare_batch_f32");
        } break;

        case GGML_OASISKV_OP_VERIFY_COMMIT: {
            // dst aliases attn_out; src[1] = q_cur; owning layer: src[2] = k_cur, src[3] = v_cur
            const ggml_tensor * q_cur = dst->src[1];
            GGML_ASSERT(q_cur && q_cur->type == GGML_TYPE_F32 && ggml_is_contiguous(q_cur));
            const float * k_ptr = nullptr;
            const float * v_ptr = nullptr;
            if (!is_shared) {
                const ggml_tensor * k_cur = dst->src[2];
                const ggml_tensor * v_cur = dst->src[3];
                GGML_ASSERT(k_cur && v_cur);
                GGML_ASSERT(k_cur->type == GGML_TYPE_F32 && v_cur->type == GGML_TYPE_F32);
                GGML_ASSERT(ggml_is_contiguous(k_cur) && ggml_is_contiguous(v_cur));
                k_ptr = static_cast<const float *>(k_cur->data);
                v_ptr = static_cast<const float *>(v_cur->data);
            }
            const int32_t b_seq = (n_decode_slots > 0) ? n_decode_slots : 1;
            const int32_t k_per_seq = desc->step->verify_tokens_per_seq;
            GGML_ASSERT(k_per_seq >= 2 && k_per_seq <= GGML_OASISKV_MAX_VERIFY_TOKENS);
            GGML_ASSERT(b_seq * k_per_seq == n_tokens);
            check_status(pool->verify_commit_batch_f32(
                layer,
                desc->step->decode_slot_ids,
                desc->step->decode_positions,
                b_seq,
                k_per_seq,
                static_cast<const float *>(q_cur->data),
                k_ptr,
                v_ptr,
                stream), "verify_commit_batch_f32");
        } break;

        default:
            GGML_ABORT("Unknown OasisKV op_kind: %d", desc->op_kind);
    }
}

const struct ggml_oasiskv_api * ggml_cuda_oasiskv_get_api(void) {
    static const ggml_oasiskv_api api = {
        /*.version                      =*/ GGML_OASISKV_API_VERSION,
        /*.dev_get_index                =*/ api_dev_get_index,
        /*.estimate_footprint           =*/ api_estimate_footprint,
        /*.pool_create                  =*/ api_pool_create,
        /*.pool_destroy                 =*/ api_pool_destroy,
        /*.pool_reset_all               =*/ api_pool_reset_all,
        /*.pool_reset_slot              =*/ api_pool_reset_slot,
        /*.pool_truncate_slot           =*/ api_pool_truncate_slot,
        /*.pool_copy_slot               =*/ api_pool_copy_slot,
        /*.pool_sync_bg                 =*/ api_pool_sync_bg,
        /*.pool_get_view                =*/ api_pool_get_view,
        /*.pool_ensure_prefill_scratch  =*/ api_pool_ensure_prefill_scratch,
        /*.pool_release_prefill_scratch =*/ api_pool_release_prefill_scratch,
        /*.pool_ensure_decode_gather    =*/ api_pool_ensure_decode_gather,
        /*.pool_ensure_verify_scratch   =*/ api_pool_ensure_verify_scratch,
        /*.pool_release_verify_scratch  =*/ api_pool_release_verify_scratch,
        /*.state_export_slot_size       =*/ api_state_export_slot_size,
        /*.state_export_slot            =*/ api_state_export_slot,
        /*.state_free                   =*/ api_state_free,
        /*.state_import_slot            =*/ api_state_import_slot,
        /*.wrap_dev_ptr                 =*/ api_wrap_dev_ptr,
        /*.cpu_abort_guard              =*/ oasiskv_cpu_abort_guard,
    };
    return &api;
}
