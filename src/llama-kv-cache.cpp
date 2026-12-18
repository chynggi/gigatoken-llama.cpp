#include "llama-kv-cache.h"

#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-context.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>

static bool ggml_is_power_of_2(int n) {
    return (n & (n - 1)) == 0;
}

// orthonormal Walsh-Hadamard rotation matrix
// note: res^2 == I
static void ggml_gen_hadamard(ggml_tensor * tensor) {
    assert(tensor->type == GGML_TYPE_F32);

    const int n = tensor->ne[0];

    assert(ggml_is_power_of_2(n));
    assert(tensor->ne[1] == n);
    assert(tensor->ne[2] == 1);
    assert(tensor->ne[3] == 1);

    std::vector<float> data_f32;

    float * data = (float *) tensor->data;

    if (tensor->type != GGML_TYPE_F32) {
        data_f32.resize(n*n);
        data = data_f32.data();
    }

    data[0*n + 0] = 1.0 / sqrtf(n);

    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < s; i++) {
            for (int j = 0; j < s; j++) {
                const float val = data[i*n + j];

                data[(i + s)*n + (j    )] =  val;
                data[(i    )*n + (j + s)] =  val;
                data[(i + s)*n + (j + s)] = -val;
            }
        }
    }

    if (tensor->type != GGML_TYPE_F32) {
        ggml_quantize_chunk(tensor->type, data, tensor->data, 0, 1, n*n, nullptr);
    }
}

//
// llama_kv_cache
//

llama_kv_cache::llama_kv_cache(
        const llama_model & model,
                     bool   no_alloc,
      const llama_hparams & hparams,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share,
               const char * name_tag,
                     bool   is_indexer,
      const llama_oasiskv_params & oasiskv,
                     bool   kv_ssd,
                 uint32_t   kv_ram_mib,
             const char *   kv_ssd_dir) :
    model(model), hparams(hparams), v_trans(v_trans),
    n_seq_max(n_seq_max), n_stream(unified ? 1 : n_seq_max), n_swa(n_swa), is_indexer(is_indexer),
    attn_rot_bufs(no_alloc), swa_type(swa_type), ctxs_bufs(no_alloc),
    other(static_cast<llama_kv_cache *>(mem_other)),
    v_cells_impl(other ? other->v_cells_impl : std::make_shared<llama_kv_cells_vec>()),
    v_cells(*v_cells_impl),
    type_k_val(type_k),
    type_v_val(type_v),
    offload_kqv(offload),
    kv_ssd_enabled(kv_ssd) {

    // shared cells view the source cache's K/V tensors, so the cell count
    // follows the source allocation: a fitted target can be smaller than the
    // draft default and oversized views would overflow the source tensors
    if (other) {
        const uint32_t size_other = other->get_size();
        if (kv_size != size_other) {
            LLAMA_LOG_WARN("%s: kv_size = %u overridden to %u to match the shared source cache\n", __func__, kv_size, size_other);
            kv_size = size_other;
        }
    }

    const uint32_t n_layer = hparams.n_layer_all;

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    // create a context for each buffer type
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(2u*(1 + n_stream)*n_layer*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    GGML_ASSERT(n_stream == 1 || n_stream == n_seq_max);

    v_heads.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_heads[s] = 0;
    }

    v_cells.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].resize(kv_size);
    }

    // by default, all sequence ids are mapped to the 0th stream
    seq_to_stream.resize(LLAMA_MAX_SEQ, 0);

    if (n_stream > 1) {
        seq_to_stream.resize(n_stream, 0);
        for (uint32_t s = 0; s < n_stream; ++s) {
            seq_to_stream[s] = s;
        }
    }

    // [TAG_V_CACHE_VARIABLE]
    if (v_trans && hparams.is_n_embd_v_gqa_variable()) {
        LLAMA_LOG_WARN("%s: the V embeddings have different sizes across layers and FA is not enabled - padding V cache to %d\n",
                __func__, hparams.n_embd_v_gqa_max());
    }

    const bool is_mla = hparams.is_mla();

    if (oasiskv.enabled && !is_indexer && !is_mla && n_swa == 0 && other == nullptr) {
        if (share != nullptr) {
            throw std::runtime_error("OasisKV (--oasiskv) does not support shared/reused KV layers");
        }
        if (n_seq_max < 1 || n_seq_max > LLAMA_MAX_SEQ) {
            throw std::runtime_error(format("OasisKV (--oasiskv) requires 1 <= n_seq_max <= %d (got %u)", LLAMA_MAX_SEQ, n_seq_max));
        }
        if (!offload) {
            throw std::runtime_error("OasisKV (--oasiskv) requires GPU KV offload");
        }
        if ((type_k != GGML_TYPE_F16 && type_k != GGML_TYPE_BF16) || type_v != type_k) {
            throw std::runtime_error("OasisKV (--oasiskv) hot slab requires matching F16 or BF16 KV cache types (-ctk f16 -ctv f16 or bf16)");
        }

        // Group participating full-attention layers by backend device (CUDA0 / ROCm0 / ...).
        // Keyed by ggml_backend_dev_t: the backend-local index alone is ambiguous across backends.
        struct dev_group {
            int32_t                    device_id = -1;
            ggml_backend_dev_t         dev       = nullptr;
            std::string                dev_name;
            ggml_backend_buffer_type_t buft      = nullptr;
            const ggml_oasiskv_api   * api       = nullptr;
            std::vector<uint32_t>      layer_ids;
            std::vector<int32_t>       layer_kv_source;      // local pool index (self if owner, < self if shared)
            std::vector<int32_t>       layer_kv_source_il;   // -1 if owner, else model layer id of source
            int32_t                    n_head_q  = 0;
            int32_t                    n_head_kv = 0;
            int32_t                    head_dim  = 0;
            int32_t                    rope_dim  = 0;
        };

        // Insertion-ordered (first layer on each device wins) so pool order is deterministic,
        // independent of device handle addresses. Linear lookup: a handful of devices at most.
        std::vector<dev_group> groups;
        auto get_group = [&groups](ggml_backend_dev_t dev) -> dev_group & {
            for (auto & g : groups) {
                if (g.dev == dev) {
                    return g;
                }
            }
            groups.emplace_back();
            return groups.back();
        };
        std::unordered_map<uint32_t, std::pair<ggml_backend_dev_t, int32_t>> model_il_to_dev_local;
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (filter && !filter(il)) {
                continue;
            }
            const int32_t il_reuse = reuse ? reuse(il) : -1;
            const bool is_shared_il = (!hparams.has_kv(il) || il_reuse >= 0);
            if (is_shared_il) {
                if (hparams.has_kv(il) || il_reuse < 0 || (uint32_t) il_reuse >= il) {
                    throw std::runtime_error(format(
                        "OasisKV (--oasiskv) invalid shared/reused KV layer configuration (layer %u, reuse=%d, has_kv=%d)",
                        il, il_reuse, (int) hparams.has_kv(il)));
                }
            }

            auto * dev = model.dev_layer(il);
            auto * reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            auto get_api = reg ? (ggml_backend_oasiskv_get_api_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_oasiskv_get_api") : nullptr;
            if (!get_api) {
                throw std::runtime_error(format(
                    "OasisKV (--oasiskv) requires a GPU backend with OasisKV support (CUDA, ROCm or Metal); layer %u assigned to '%s'",
                    il, dev ? ggml_backend_dev_name(dev) : "none"));
            }
            const char * dev_name = ggml_backend_dev_name(dev);
            const ggml_oasiskv_api * api = get_api();
            if (!api || api->version != GGML_OASISKV_API_VERSION ||
                !api->pool_ensure_verify_scratch || !api->pool_release_verify_scratch) {
                throw std::runtime_error(format(
                    "OasisKV backend API version mismatch on %s (libllama expects v%u, backend provides v%u)",
                    dev_name, (unsigned) GGML_OASISKV_API_VERSION, api ? (unsigned) api->version : 0u));
            }

            const int32_t device_id = api->dev_get_index(dev);
            if (device_id < 0) {
                throw std::runtime_error(format(
                    "OasisKV (--oasiskv) layer %u is on device '%s', which does not support OasisKV",
                    il, dev_name));
            }

            const int32_t h_q  = (int32_t) hparams.n_head(il);
            const int32_t h_kv = (int32_t) hparams.n_head_kv(il);
            const int32_t d_k  = (int32_t) hparams.n_embd_head_k(il);
            const int32_t d_v  = (int32_t) hparams.n_embd_head_v(il);
            if (d_k != d_v) {
                throw std::runtime_error(format(
                    "OasisKV (--oasiskv) requires head_dim_k == head_dim_v (layer %u has %d != %d)", il, d_k, d_v));
            }
            const int32_t r_dim = hparams.has_rope(il)
                ? std::clamp<int32_t>((int32_t) hparams.n_rot(il), 0, d_k)
                : 0;

            auto & g = get_group(dev);
            int32_t src_local = (int32_t) g.layer_ids.size();
            int32_t src_il    = -1;
            if (is_shared_il) {
                auto it_src = model_il_to_dev_local.find((uint32_t) il_reuse);
                if (it_src == model_il_to_dev_local.end()) {
                    throw std::runtime_error(format(
                        "OasisKV (--oasiskv) shared KV layer %u references source layer %d outside this KV cache",
                        il, il_reuse));
                }
                if (it_src->second.first != dev) {
                    throw std::runtime_error(format(
                        "OasisKV (--oasiskv) shared KV layer %u (%s) must reside on the same GPU as source layer %d (%s)",
                        il, dev_name, il_reuse, ggml_backend_dev_name(it_src->second.first)));
                }
                src_local = it_src->second.second;
                if (g.layer_kv_source[src_local] != src_local) {
                    throw std::runtime_error(format(
                        "OasisKV (--oasiskv) chained shared KV layer %u -> %d is not supported",
                        il, il_reuse));
                }
                src_il = il_reuse;
            }
            if (g.layer_ids.empty()) {
                g.device_id = device_id;
                g.dev       = dev;
                g.dev_name  = dev_name;
                g.buft      = ggml_backend_dev_buffer_type(dev);
                g.api       = api;
                g.n_head_q  = h_q;
                g.n_head_kv = h_kv;
                g.head_dim  = d_k;
                g.rope_dim  = r_dim;
            } else if (g.n_head_q != h_q || g.n_head_kv != h_kv || g.head_dim != d_k || g.rope_dim != r_dim) {
                throw std::runtime_error(format(
                    "OasisKV (--oasiskv) requires uniform (H_q, H_kv, D, n_rot) across full-attention layers on %s", dev_name));
            }
            const int32_t cur_local = (int32_t) g.layer_ids.size();
            g.layer_ids.push_back(il);
            g.layer_kv_source.push_back(src_local);
            g.layer_kv_source_il.push_back(src_il);
            model_il_to_dev_local[il] = { dev, cur_local };
        }

        if (groups.empty()) {
            throw std::runtime_error("OasisKV (--oasiskv): no full-attention layers found");
        }

        // Canonical deterministic order: backend registry name, then ascending device ordinal.
        // Preserves legacy v6 multi-GPU OKVS/OKV2 snapshot pool ordering (e.g. CUDA0 before CUDA1
        // even under --device CUDA1,CUDA0) while staying address-independent across mixed backends.
        std::sort(groups.begin(), groups.end(), [](const dev_group & a, const dev_group & b) {
            const char * reg_a = ggml_backend_reg_name(ggml_backend_dev_backend_reg(a.dev));
            const char * reg_b = ggml_backend_reg_name(ggml_backend_dev_backend_reg(b.dev));
            const int cmp = std::strcmp(reg_a ? reg_a : "", reg_b ? reg_b : "");
            if (cmp != 0) {
                return cmp < 0;
            }
            return a.device_id < b.device_id;
        });

        int32_t total_full_layers = 0;
        for (const auto & g : groups) {
            total_full_layers += (int32_t) g.layer_ids.size();
        }
        int32_t resolved_resident = oasiskv.resident_tokens;
        if (resolved_resident == 0) {
            // Principled auto-sizing matching oasiskv_auto_window_size(L_full, L_total):
            // clamp(round_256(2048 * (L_full / 10)^0.35 * (r_full / 0.25)^0.25), 2048, 4096)
            const double r_full = (double) total_full_layers / (double) std::max<uint32_t>(1u, n_layer);
            const double raw    = 2048.0 * std::pow((double) total_full_layers / 10.0, 0.35) * std::pow(r_full / 0.25, 0.25);
            const int32_t rnd   = (int32_t) (std::floor(raw / 256.0 + 0.5)) * 256;
            resolved_resident   = std::clamp<int32_t>(rnd, 2048, 4096);
        }
        if (resolved_resident < 256 || (resolved_resident % 256) != 0) {
            throw std::runtime_error("OasisKV --oasiskv-resident / --oasiskv-window must be 0 (auto) or a positive multiple of 256 (e.g. 2048)");
        }

        const int32_t B = 16;
        int32_t W = resolved_resident / B;
        int32_t sink_blocks  = (W >= 32) ? 4 : 2;
        int32_t local_blocks = (W >= 32) ? 12 : 4;
        const int64_t n_rel_extent64 = (int64_t) hparams.n_relative_extent;
        if (n_rel_extent64 > INT32_MAX) {
            throw std::runtime_error("OasisKV: hparams.n_relative_extent exceeds INT32_MAX");
        }
        const int32_t n_rel_extent = (int32_t) n_rel_extent64;
        if (n_rel_extent64 > 0) {
            // Keep all tokens with distance < n_relative_extent strictly inside the head-invariant
            // local ring + open block even at open_off == 0: requires (local_blocks - 1) * B + 1 >= extent.
            const int64_t min_local64 = 1LL + ((n_rel_extent64 - 1LL + B - 1LL) / B);
            if (min_local64 > INT32_MAX) {
                throw std::runtime_error("OasisKV: n_relative_extent requires local_blocks exceeding INT32_MAX");
            }
            if (local_blocks < (int32_t) min_local64) {
                local_blocks = (int32_t) min_local64;
            }
            if (W < sink_blocks + local_blocks + 1) {
                int64_t min_res64 = GGML_PAD((int64_t(sink_blocks) + int64_t(local_blocks) + 1LL) * B, 256);
                if (min_res64 / B >= 32 && sink_blocks < 4) {
                    sink_blocks = 4;
                    min_res64 = GGML_PAD((int64_t(sink_blocks) + int64_t(local_blocks) + 1LL) * B, 256);
                }
                if (min_res64 > INT32_MAX) {
                    throw std::runtime_error("OasisKV: n_relative_extent requires resident window exceeding INT32_MAX");
                }
                const int32_t min_resident = (int32_t) min_res64;
                LLAMA_LOG_WARN("%s: OasisKV --oasiskv-resident %d too small for n_relative_extent=%d (requires local_blocks>=%d); raising to %d tokens\n",
                        __func__, resolved_resident, n_rel_extent, local_blocks, min_resident);
                resolved_resident = min_resident;
                W = resolved_resident / B;
                sink_blocks = (W >= 32) ? 4 : 2;
            }
        }
        const int32_t sparse_blocks = W - sink_blocks - local_blocks;
        if (sparse_blocks < 0) {
            throw std::runtime_error("OasisKV --oasiskv-resident / --oasiskv-window is too small");
        }

        size_t total_gpu_hot   = 0;
        size_t total_gpu_idx   = 0;
        size_t total_gpu_bytes = 0;
        size_t total_host_i8   = 0;

        for (auto & g : groups) {
            const int32_t dev_id = g.device_id;
            auto dp = std::make_unique<oasis_dev_pool>();
            dp->device_id = dev_id;
            dp->dev       = g.dev;
            dp->dev_name  = g.dev_name;
            dp->no_alloc  = no_alloc;
            dp->buft      = g.buft;
            dp->api       = g.api;

            const float alpha = (oasiskv.quest_alpha >= 0.0f)
                ? oasiskv.quest_alpha
                : (g.head_dim >= 256 ? 0.25f : 1.0f);

            const bool has_shared_in_group = [&]() {
                for (int32_t i = 0; i < (int32_t) g.layer_kv_source.size(); ++i) {
                    if (g.layer_kv_source[i] != i) {
                        return true;
                    }
                }
                return false;
            }();
            if (has_shared_in_group) {
                dp->layer_kv_source = g.layer_kv_source;
            }

            dp->cfg = {
                /*.n_full_layers     =*/ (int32_t) g.layer_ids.size(),
                /*.n_slots           =*/ (int32_t) n_seq_max,
                /*.n_head_q          =*/ g.n_head_q,
                /*.n_head_kv         =*/ g.n_head_kv,
                /*.head_dim          =*/ g.head_dim,
                /*.block_size        =*/ B,
                /*.sink_blocks       =*/ sink_blocks,
                /*.sparse_blocks     =*/ sparse_blocks,
                /*.local_blocks      =*/ local_blocks,
                /*.max_seq_len       =*/ std::max<int32_t>((int32_t) kv_size, resolved_resident),
                /*.transfer_cap_c    =*/ oasiskv.transfer_cap,
                /*.quest_alpha       =*/ alpha,
                /*.index_mode        =*/ oasiskv.index_mode,
                /*.host_quant        =*/ oasiskv.host_quant,
                /*.sphere_beta       =*/ oasiskv.sphere_beta,
                /*.rope_dim          =*/ g.rope_dim,
                /*.n_relative_extent =*/ n_rel_extent,
                /*.kv_type           =*/ type_k,
                /*.device_id         =*/ dev_id,
                /*.layer_kv_source   =*/ dp->layer_kv_source.empty() ? nullptr : dp->layer_kv_source.data(),
                /*.n_layer_kv_source =*/ (int32_t) dp->layer_kv_source.size(),
            };

            g.api->estimate_footprint(&dp->cfg, &dp->footprint);
            total_gpu_hot   += dp->footprint.gpu_hot_kv_bytes;
            total_gpu_idx   += dp->footprint.gpu_index_bytes;
            total_gpu_bytes += dp->footprint.gpu_total_bytes;
            total_host_i8   += dp->footprint.host_pinned_kv_bytes;

            if (!no_alloc) {
                char err_buf[512] = {};
                dp->pool = g.api->pool_create(&dp->cfg, err_buf, sizeof(err_buf));
                if (!dp->pool) {
                    throw std::runtime_error(format("OasisKV pool_create(%s) failed: %s", g.dev_name.c_str(), err_buf));
                }
            }

            // Register pool immediately so member-order unwinding destroys oasis_ext_bufs/oasis_ctxs BEFORE oasis_pools
            oasis_dev_pool * dp_raw = dp.get();
            oasis_pools.push_back(std::move(dp));

            ggml_init_params init_p = {
                /*.mem_size   =*/ size_t(4u * g.layer_ids.size() * ggml_tensor_overhead() + 4096u),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr octx(ggml_init(init_p));
            if (!octx) {
                throw std::runtime_error("OasisKV: failed to create ggml_context for hot-slab tensor descriptors");
            }

            ggml_backend_buffer_ptr dummy_buf;
            if (no_alloc) {
                dummy_buf.reset(ggml_backend_buft_alloc_buffer(g.buft, /*size =*/ 0));
                if (!dummy_buf) {
                    throw std::runtime_error("OasisKV: failed to create dummy no_alloc buffer");
                }
            }

            for (int32_t local_l = 0; local_l < (int32_t) g.layer_ids.size(); ++local_l) {
                const uint32_t il = g.layer_ids[local_l];

                ggml_tensor * hot_k       = ggml_new_tensor_4d(octx.get(), type_k, g.head_dim, resolved_resident, g.n_head_kv, n_seq_max);
                ggml_tensor * hot_v       = ggml_new_tensor_4d(octx.get(), type_v, g.head_dim, resolved_resident, g.n_head_kv, n_seq_max);
                ggml_tensor * hot_mask    = ggml_new_tensor_4d(octx.get(), GGML_TYPE_F16, resolved_resident, 1, 1, n_seq_max); // shared ne[2]=1 across heads (enables D=512 MMA FA & indexed bias)
                ggml_tensor * hot_rel_pos = (n_rel_extent > 0)
                    ? ggml_new_tensor_2d(octx.get(), GGML_TYPE_I32, resolved_resident, n_seq_max)
                    : nullptr;

                ggml_format_name(hot_k,    "oasiskv_%sk_l%u",    name_tag, il);
                ggml_format_name(hot_v,    "oasiskv_%sv_l%u",    name_tag, il);
                ggml_format_name(hot_mask, "oasiskv_%smask_l%u", name_tag, il);
                if (hot_rel_pos) {
                    ggml_format_name(hot_rel_pos, "oasiskv_%srel_pos_l%u", name_tag, il);
                }

                if (no_alloc) {
                    hot_k->buffer    = dummy_buf.get();
                    hot_v->buffer    = dummy_buf.get();
                    hot_mask->buffer = dummy_buf.get();
                    if (hot_rel_pos) {
                        hot_rel_pos->buffer = dummy_buf.get();
                    }
                } else {
                    ggml_oasiskv_hot_view view{};
                    if (!g.api->pool_get_view(dp_raw->pool, local_l, &view)) {
                        throw std::runtime_error(format("OasisKV: pool_get_view failed for layer %u", il));
                    }

                    ggml_backend_buffer_ptr bk(g.api->wrap_dev_ptr(dev_id, view.k_data, view.k_bytes));
                    ggml_backend_buffer_ptr bv(g.api->wrap_dev_ptr(dev_id, view.v_data, view.v_bytes));
                    ggml_backend_buffer_ptr bm(g.api->wrap_dev_ptr(dev_id, view.mask_f16_data, view.mask_bytes));
                    if (!bk || !bv || !bm) {
                        throw std::runtime_error("OasisKV: wrap_dev_ptr returned null buffer");
                    }

                    hot_k->buffer    = bk.get();
                    hot_k->data      = view.k_data;
                    hot_v->buffer    = bv.get();
                    hot_v->data      = view.v_data;
                    hot_mask->buffer = bm.get();
                    hot_mask->data   = view.mask_f16_data;

                    oasis_ext_bufs.push_back(std::move(bk));
                    oasis_ext_bufs.push_back(std::move(bv));
                    oasis_ext_bufs.push_back(std::move(bm));

                    if (hot_rel_pos) {
                        if (!view.rel_pos_data || view.rel_pos_bytes == 0) {
                            throw std::runtime_error(format("OasisKV: missing hot_rel_pos view for layer %u", il));
                        }
                        ggml_backend_buffer_ptr br(g.api->wrap_dev_ptr(dev_id, view.rel_pos_data, view.rel_pos_bytes));
                        if (!br) {
                            throw std::runtime_error("OasisKV: wrap_dev_ptr returned null buffer for hot_rel_pos");
                        }
                        hot_rel_pos->buffer = br.get();
                        hot_rel_pos->data   = view.rel_pos_data;
                        oasis_ext_bufs.push_back(std::move(br));
                    }
                }

                auto info = std::make_unique<oasis_layer_info>();
                info->dev_pool     = dp_raw;
                info->oasis_layer  = local_l;
                info->kv_source_il = g.layer_kv_source_il[local_l];
                info->hot_k        = hot_k;
                info->hot_v        = hot_v;
                info->hot_mask     = hot_mask;
                info->hot_rel_pos  = hot_rel_pos;

                auto make_desc = [&](int32_t kind) -> ggml_oasiskv_op_desc {
                    return {
                        /*.magic       =*/ GGML_OASISKV_CUSTOM_MAGIC,
                        /*.op_kind     =*/ kind,
                        /*.device_id   =*/ dev_id,
                        /*.oasis_layer =*/ local_l,
                        /*.owner_api   =*/ g.api,
                        /*.owner_dev   =*/ g.dev,
                        /*.pool        =*/ dp_raw->pool,
                        /*.step        =*/ &oasis_step,
                    };
                };
                info->desc_decode_append        = make_desc(GGML_OASISKV_OP_DECODE_APPEND);
                info->desc_decode_append_gather = make_desc(GGML_OASISKV_OP_DECODE_APPEND_GATHER);
                info->desc_decode_lookahead     = make_desc(GGML_OASISKV_OP_DECODE_LOOKAHEAD);
                info->desc_prefill_materialize  = make_desc(GGML_OASISKV_OP_PREFILL_MATERIALIZE);
                info->desc_prefill_mask         = make_desc(GGML_OASISKV_OP_PREFILL_MASK);
                info->desc_prefill_rel_pos      = make_desc(GGML_OASISKV_OP_PREFILL_REL_POS);
                info->desc_prefill_commit       = make_desc(GGML_OASISKV_OP_PREFILL_COMMIT);
                info->desc_verify_prepare       = make_desc(GGML_OASISKV_OP_VERIFY_PREPARE);
                info->desc_verify_commit        = make_desc(GGML_OASISKV_OP_VERIFY_COMMIT);

                oasis_layers.emplace((int32_t) il, std::move(info));

                const uint32_t scale_il = (g.layer_kv_source_il[local_l] >= 0) ? (uint32_t) g.layer_kv_source_il[local_l] : il;
                map_layer_ids[(int32_t) il] = (int32_t) layers.size();
                layers.push_back({ il, hot_k, hot_v, model.layers[scale_il].k_cache_s, model.layers[scale_il].v_cache_s, { hot_k }, { hot_v }, nullptr, nullptr });
            }

            if (dummy_buf) {
                dp_raw->dummy_buf = std::move(dummy_buf);
            }
            oasis_ctxs.push_back(std::move(octx));
        }

        oasis_enabled    = true;
        oasis_hot_kv_len = resolved_resident;
        oasis_slot_poisoned.assign(n_seq_max, 0);

        const bool is_sphere_idx = (oasiskv.index_mode == LLAMA_OASISKV_INDEX_SPHERE_INT4);
        const bool is_wht4_host  = (oasiskv.host_quant == LLAMA_OASISKV_HOST_QUANT_WHT_INT4);
        const int32_t log_rope_dim = oasis_pools.empty() ? 0 : oasis_pools[0]->cfg.rope_dim;
        LLAMA_LOG_INFO("%s: OasisKV enabled (%zu full-attn layers across %zu GPU device(s), n_slots=%u, n_ctx_seq=%u, hot=%d tokens/slot [sink=%d, sparse=%d, local=%d, B=%d], C=%d, index=%s%s, host_quant=%s, dtype=%s)\n",
                __func__, layers.size(), oasis_pools.size(), n_seq_max, kv_size, oasis_hot_kv_len,
                sink_blocks, sparse_blocks, local_blocks, B, oasiskv.transfer_cap,
                is_sphere_idx ? "sphere-int4" : "quest-int8",
                is_sphere_idx
                    ? format(" (beta=%.2f, rope_dim=%d)", oasiskv.sphere_beta, log_rope_dim).c_str()
                    : format(" (alpha=%.2f)", oasis_pools.empty() ? oasiskv.quest_alpha : oasis_pools[0]->cfg.quest_alpha).c_str(),
                is_wht4_host ? "wht-int4" : "int8",
                ggml_type_name(type_k));
        LLAMA_LOG_INFO("%s: OasisKV max memory (%u slot(s), lazy host alloc): GPU hot=%.2f MiB, GPU %s index=%.2f MiB, GPU total=%.2f MiB, Host pinned %s KV=%.2f MiB\n",
                __func__, n_seq_max,
                total_gpu_hot   / (1024.0 * 1024.0),
                is_sphere_idx ? "SphereIndex INT4" : "Quest INT8",
                total_gpu_idx   / (1024.0 * 1024.0),
                total_gpu_bytes / (1024.0 * 1024.0),
                is_wht4_host ? "WHT-INT4" : "INT8",
                total_host_i8   / (1024.0 * 1024.0));

        const char * LLAMA_KV_CACHE_DEBUG = getenv("LLAMA_KV_CACHE_DEBUG");
        debug = LLAMA_KV_CACHE_DEBUG ? atoi(LLAMA_KV_CACHE_DEBUG) : 0;
        return;
    }

    for (uint32_t il = 0; il < n_layer; il++) {
        if (!hparams.has_kv(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: does not have KV cache\n", __func__, il);
            continue;
        }

        if (filter && !filter(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: filtered\n", __func__, il);
            continue;
        }

        if (share && other) {
            const int32_t il_share = share(il);

            if (il_share >= 0) {
                const auto & layer_share = other->layers[other->map_layer_ids[il_share]];

                LLAMA_LOG_WARN("%s: layer %3d: sharing with layer %d. k = %p, v = %p\n", __func__, il, il_share,
                        layer_share.k->data, layer_share.v->data);

                map_layer_ids[il] = layers.size();

                layers.push_back(layer_share);
                layers.back().il = il;

                continue;
            }
        }

        if (n_embd_head_k_all == 0) {
            n_embd_head_k_all = (int32_t) hparams.n_embd_head_k(il);
        } else if (n_embd_head_k_all > 0 && n_embd_head_k_all != (int32_t) hparams.n_embd_head_k(il)) {
            n_embd_head_k_all = -1;
        }

        if (!is_mla) {
            if (n_embd_head_v_all == 0) {
                n_embd_head_v_all = (int32_t) hparams.n_embd_head_v(il);
            } else if (n_embd_head_v_all > 0 && n_embd_head_v_all != (int32_t) hparams.n_embd_head_v(il)) {
                n_embd_head_v_all = -1;
            }
        }

        // [TAG_V_CACHE_VARIABLE]
        const uint32_t n_embd_k_gqa =            hparams.n_embd_k_gqa(il);
        const uint32_t n_embd_v_gqa = !v_trans ? hparams.n_embd_v_gqa(il) : hparams.n_embd_v_gqa_max();

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = model.dev_layer(il);
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);
        }

        LLAMA_LOG_DEBUG("%s: layer %3d: dev = %s\n", __func__, il, dev_name);

        ggml_tensor * k = nullptr;
        ggml_tensor * v = nullptr;
        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        if (!kv_ssd_enabled) {
            ggml_context * ctx = ctx_for_buft(buft);
            if (!ctx) {
                throw std::runtime_error("failed to create ggml context for kv cache");
            }

            const bool has_k = true;
            const bool has_v = !is_mla;

            k = has_k ? ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_size, n_stream) : nullptr;
            v = has_v ? ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_size, n_stream) : nullptr;

            has_k && ggml_format_name(k, "cache_%sk_l%d", name_tag, il);
            has_v && ggml_format_name(v, "cache_%sv_l%d", name_tag, il);

            for (uint32_t s = 0; s < n_stream; ++s) {
                k_stream.push_back(has_k ? ggml_view_2d(ctx, k, n_embd_k_gqa, kv_size, k->nb[1], s*k->nb[2]) : nullptr);
                v_stream.push_back(has_v ? ggml_view_2d(ctx, v, n_embd_v_gqa, kv_size, v->nb[1], s*v->nb[2]) : nullptr);
            }
        }

        map_layer_ids[il] = layers.size();

        layers.push_back({ il, k, v, model.layers[il].k_cache_s, model.layers[il].v_cache_s, k_stream, v_stream, });
    }

    if (reuse) {
        LLAMA_LOG_DEBUG("%s: reusing layers:\n", __func__);

        for (uint32_t il = 0; il < n_layer; il++) {
            const int32_t il_reuse = reuse(il);

            if (il_reuse < 0) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: no reuse\n", __func__, il);
                continue;
            }

            if (filter && !filter(il)) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: filtered\n", __func__, il);
                continue;
            }

            GGML_ASSERT(map_layer_ids.find(il_reuse) != map_layer_ids.end());

            map_layer_ids[il] = map_layer_ids[il_reuse];

            LLAMA_LOG_DEBUG("%s: - layer %3d: reuse layer %d, is_swa = %d\n", __func__, il, il_reuse, hparams.is_swa(il));
        }
    }

    // allocate the tensors and initialize the buffers to avoid NaNs in the padding
    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "kv cache");

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    if (kv_ssd_enabled && !no_alloc && !layers.empty()) {
        const uint32_t il0 = layers[0].il;
        llama_kv_ssd_tier::params sp{};
        sp.ssd_dir       = kv_ssd_dir ? kv_ssd_dir : "";
        sp.ram_mib       = kv_ram_mib ? kv_ram_mib : 1024;
        sp.n_layers      = (uint32_t) layers.size();
        sp.kv_size       = kv_size;
        sp.n_stream      = n_stream;
        sp.cells_per_blk = hparams.indexer_kpool > 0 ? hparams.indexer_kpool : 4;
        sp.type_k        = type_k;
        sp.type_v        = type_v;
        sp.n_embd_k_gqa  = hparams.n_embd_k_gqa(il0);
        sp.n_embd_v_gqa  = hparams.n_embd_v_gqa(il0);

        ssd_tier = std::make_unique<llama_kv_ssd_tier>();
        std::string err;
        if (!ssd_tier->init(sp, &err)) {
            throw std::runtime_error("failed to initialize --kv-ssd tier: " + err);
        }
    }

    {
        const size_t memory_size_k = size_k_bytes();
        const size_t memory_size_v = size_v_bytes();

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u/%u seqs), K (%s): %7.2f MiB, V (%s): %7.2f MiB\n", __func__,
                (float)(memory_size_k + memory_size_v) / (1024.0f * 1024.0f), kv_size, (int) layers.size(), n_seq_max, n_stream,
                ggml_type_name(type_k), (float)memory_size_k / (1024.0f * 1024.0f),
                ggml_type_name(type_v), (float)memory_size_v / (1024.0f * 1024.0f));
    }

    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        n_embd_head_k_all = other->n_embd_head_k_all;
        n_embd_head_v_all = other->n_embd_head_v_all;

        n_rot_k = other->n_rot_k;
        n_rot_v = other->n_rot_v;
    } else {
        // two knobs turn the same thing off: the environment variable, for the whole process, and
        //   the model setting, for the contexts of one model - see llama_model_set_attn_rot
        const char * env_rot_disable = getenv("LLAMA_ATTN_ROT_DISABLE");

        const bool attn_rot_disable = !model.attn_rot || (env_rot_disable != nullptr && atoi(env_rot_disable) != 0);
        if (attn_rot_disable) {
            LLAMA_LOG_INFO("%s: attention rotation force disabled (%s)\n", __func__,
                    model.attn_rot ? "LLAMA_ATTN_ROT_DISABLE" : "llama_model_set_attn_rot");
        }

        bool attn_rot_k =
            !attn_rot_disable &&
            n_embd_head_k_all > 0 &&
            ggml_is_quantized(type_k) &&
            hparams.n_embd_head_k() % 64 == 0;

        // always create Hadamard rotation tensors for lightning indexer keys
        if (model.lid_k_hdmd() && hparams.n_embd_head_k_full == hparams.indexer_head_size) {
            attn_rot_k = true;
        }

        const bool attn_rot_v =
            !attn_rot_disable &&
            n_embd_head_v_all > 0 &&
            ggml_is_quantized(type_v) &&
            hparams.n_embd_head_v() % 64 == 0;

        if (attn_rot_k) {
            n_rot_k = 64;

            // TODO: investigate if using the smallest rotation matrix is beneficial also for K (similar as for V)
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4141323088
            while (n_embd_head_k_all % (2*n_rot_k) == 0) {
                n_rot_k *= 2;
            }
        }
        if (attn_rot_v) {
            n_rot_v = 64;
            // using smaller rotation matrices for V seems beneficial
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4146397570
            //while (hparams.n_embd_head_v() % (2*n_rot_v) == 0) {
            //    n_rot_v *= 2;
            //}
        }
    }

    LLAMA_LOG_INFO("%s: n_rot_k = %u, n_embd_head_k_all = %d\n", __func__, n_rot_k, n_embd_head_k_all);
    LLAMA_LOG_INFO("%s: n_rot_v = %u, n_embd_head_k_all = %d\n", __func__, n_rot_v, n_embd_head_v_all);

    // pre-compute the haramard matrices and keep them in host memory
    if (n_rot_k || n_rot_v) {
        for (int64_t n = 64; n <= std::max(n_embd_head_k_all, n_embd_head_v_all); n *= 2) {
            attn_rot_hadamard[n] = std::vector<float>(n*n);

            ggml_init_params params = {
                /* .mem_size   = */ 1*ggml_tensor_overhead(),
                /* .mem_buffer = */ nullptr,
                /* .no_alloc   = */ true,
            };

            ggml_context_ptr ctx { ggml_init(params) };

            ggml_tensor * tmp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n);
            tmp->data = attn_rot_hadamard[n].data();

            ggml_gen_hadamard(tmp);
        }
    }

    init_rotation(name_tag);

    const char * LLAMA_KV_CACHE_DEBUG = getenv("LLAMA_KV_CACHE_DEBUG");
    debug = LLAMA_KV_CACHE_DEBUG ? atoi(LLAMA_KV_CACHE_DEBUG) : 0;
}

llama_kv_cache::~llama_kv_cache() {
    // Release non-owning ggml buffer wrappers & tensor contexts BEFORE destroying backend pools
    // (also guaranteed by member declaration order: oasis_pools precedes oasis_layers/oasis_ctxs/oasis_ext_bufs)
    oasis_layers.clear();
    oasis_ext_bufs.clear();
    oasis_ctxs.clear();
    oasis_pools.clear();
}

bool llama_kv_cache::is_oasis_slot_poisoned(int32_t slot_id) const {
    return oasis_enabled && slot_id >= 0 && (size_t) slot_id < oasis_slot_poisoned.size() && oasis_slot_poisoned[slot_id] != 0;
}

void llama_kv_cache::erase_seq_cells(llama_seq_id seq_id) {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    const uint32_t strm = seq_to_stream[seq_id];
    auto & cells = v_cells[strm];
    auto & head  = v_heads[strm];
    const uint32_t new_head = cells.seq_rm(seq_id, 0, std::numeric_limits<llama_pos>::max());
    if (new_head != cells.size() && new_head < head) {
        head = new_head;
    }
}

bool llama_kv_cache::oasis_reset_all() {
    if (!oasis_enabled) {
        return true;
    }
    bool ok = true;
    for (auto & dp : oasis_pools) {
        if (dp) {
            if (dp->pool && dp->api) {
                char err_buf[512] = {};
                if (!dp->api->pool_reset_all(dp->pool, err_buf, sizeof(err_buf))) {
                    LLAMA_LOG_ERROR("%s: OasisKV pool_reset_all(%s) failed: %s\n", __func__, dp->dev_name.c_str(), err_buf);
                    ok = false;
                }
            }
            dp->scratch_k_buf.reset();
            dp->scratch_v_buf.reset();
            dp->scratch_k_ptr      = nullptr;
            dp->scratch_v_ptr      = nullptr;
            dp->scratch_cap_tokens = 0;
        }
    }
    std::fill(oasis_slot_poisoned.begin(), oasis_slot_poisoned.end(), ok ? 0 : 1);
    return ok;
}

bool llama_kv_cache::oasis_reset_slot(int32_t slot_id) {
    if (!oasis_enabled) {
        return true;
    }
    if (slot_id < 0 || (uint32_t) slot_id >= n_seq_max) {
        LLAMA_LOG_ERROR("%s: OasisKV slot_id %d out of range [0, %u)\n", __func__, slot_id, n_seq_max);
        return false;
    }
    bool ok = true;
    for (auto & dp : oasis_pools) {
        if (dp) {
            if (dp->pool && dp->api) {
                char err_buf[512] = {};
                if (!dp->api->pool_reset_slot(dp->pool, slot_id, err_buf, sizeof(err_buf))) {
                    LLAMA_LOG_ERROR("%s: OasisKV pool_reset_slot(%s, slot=%d) failed: %s\n",
                            __func__, dp->dev_name.c_str(), slot_id, err_buf);
                    ok = false;
                }
            }
            dp->scratch_k_buf.reset();
            dp->scratch_v_buf.reset();
            dp->scratch_k_ptr      = nullptr;
            dp->scratch_v_ptr      = nullptr;
            dp->scratch_cap_tokens = 0;
        }
    }
    if ((size_t) slot_id < oasis_slot_poisoned.size()) {
        oasis_slot_poisoned[slot_id] = ok ? 0 : 1;
    }
    return ok;
}

bool llama_kv_cache::oasis_truncate_slot(int32_t slot_id, int32_t new_seq_len) {
    if (!oasis_enabled) {
        return true;
    }
    if (slot_id < 0 || (uint32_t) slot_id >= n_seq_max) {
        LLAMA_LOG_ERROR("%s: OasisKV slot_id %d out of range [0, %u)\n", __func__, slot_id, n_seq_max);
        return false;
    }
    if (new_seq_len <= 0) {
        return oasis_reset_slot(slot_id);
    }
    if (is_oasis_slot_poisoned(slot_id)) {
        LLAMA_LOG_ERROR("%s: OasisKV cannot truncate poisoned slot %d; clear or reset the slot first\n", __func__, slot_id);
        return false;
    }
    bool ok = true;
    for (auto & dp : oasis_pools) {
        if (dp) {
            if (dp->pool && dp->api) {
                char err_buf[512] = {};
                if (!dp->api->pool_truncate_slot(dp->pool, slot_id, new_seq_len, err_buf, sizeof(err_buf))) {
                    LLAMA_LOG_ERROR("%s: OasisKV pool_truncate_slot(%s, slot=%d, len=%d) failed: %s\n",
                            __func__, dp->dev_name.c_str(), slot_id, new_seq_len, err_buf);
                    ok = false;
                }
            }
            dp->scratch_k_buf.reset();
            dp->scratch_v_buf.reset();
            dp->scratch_k_ptr      = nullptr;
            dp->scratch_v_ptr      = nullptr;
            dp->scratch_cap_tokens = 0;
        }
    }
    if (!ok && (size_t) slot_id < oasis_slot_poisoned.size()) {
        oasis_slot_poisoned[slot_id] = 1;
    }
    return ok;
}

bool llama_kv_cache::oasis_copy_slot(int32_t src_slot, int32_t dst_slot, int32_t max_copy_len) {
    if (!oasis_enabled) {
        return true;
    }
    if (src_slot < 0 || (uint32_t) src_slot >= n_seq_max || dst_slot < 0 || (uint32_t) dst_slot >= n_seq_max) {
        LLAMA_LOG_ERROR("%s: OasisKV copy_slot out of range (src=%d, dst=%d, n_seq_max=%u)\n",
                __func__, src_slot, dst_slot, n_seq_max);
        return false;
    }
    if (is_oasis_slot_poisoned(src_slot)) {
        LLAMA_LOG_ERROR("%s: OasisKV cannot copy from poisoned source slot %d\n", __func__, src_slot);
        return false;
    }
    bool ok = true;
    for (auto & dp : oasis_pools) {
        if (dp) {
            if (dp->pool && dp->api) {
                char err_buf[512] = {};
                if (!dp->api->pool_copy_slot(dp->pool, src_slot, dst_slot, max_copy_len, err_buf, sizeof(err_buf))) {
                    LLAMA_LOG_ERROR("%s: OasisKV pool_copy_slot(%s, %d -> %d, len=%d) failed: %s\n",
                            __func__, dp->dev_name.c_str(), src_slot, dst_slot, max_copy_len, err_buf);
                    ok = false;
                }
            }
            dp->scratch_k_buf.reset();
            dp->scratch_v_buf.reset();
            dp->scratch_k_ptr      = nullptr;
            dp->scratch_v_ptr      = nullptr;
            dp->scratch_cap_tokens = 0;
        }
    }
    if ((size_t) dst_slot < oasis_slot_poisoned.size()) {
        oasis_slot_poisoned[dst_slot] = ok ? 0 : 1;
    }
    if (!ok && (size_t) src_slot < oasis_slot_poisoned.size()) {
        oasis_slot_poisoned[src_slot] = 1;
    }
    return ok;
}

void llama_kv_cache::init_rotation(const char * name_tag) {
    if (!(n_rot_k || n_rot_v) || layers.empty()) {
        return;
    }

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;
    for (auto & layer : layers) {
        for (bool is_k : { true, false }) {
            const uint32_t n_rot = is_k ? n_rot_k : n_rot_v;
            auto * cache = is_k ? layer.k : layer.v;
            if (!n_rot || (!cache && !kv_ssd_enabled)) {
                continue;
            }

            const auto buft = cache
                ? ggml_backend_buffer_get_type(cache->buffer)
                : (offload_kqv ? ggml_backend_dev_buffer_type(model.dev_layer(layer.il)) : ggml_backend_cpu_buffer_type());
            auto & ctx = ctx_map[buft];
            if (!ctx) {
                ggml_init_params params = { 2*layers.size()*ggml_tensor_overhead(), nullptr, true };
                ctx.reset(ggml_init(params));
                if (!ctx) {
                    throw std::runtime_error("failed to create ggml context for rotation matrices");
                }
            }

            auto * rot = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_rot, n_rot);
            ggml_format_name(rot, "cache_%s%s_rot_l%d", name_tag, is_k ? "k" : "v", layer.il);
            (is_k ? layer.k_rot : layer.v_rot) = rot;
        }
    }

    for (auto & [buft, ctx] : ctx_map) {
        auto * buf = attn_rot_bufs.emplace(std::move(ctx), buft, "rotation matrices");
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        LLAMA_LOG_INFO("%s: %10s rotation buffer size = %8.2f MiB\n", __func__,
                ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    if (!attn_rot_bufs.no_alloc) {
        for (const auto & layer : layers) {
            for (auto * t : { layer.k_rot, layer.v_rot }) {
                if (t) {
                    ggml_backend_tensor_set(t, attn_rot_hadamard.at(t->ne[0]).data(), 0, ggml_nbytes(t));
                }
            }
        }
    }
}

void llama_kv_cache::clear(bool data) {
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].reset();
        v_heads[s] = 0;
    }

    if (oasis_enabled) {
        // Always reset OasisKV hot-slab & sequence state on cache clear
        oasis_reset_all();
        return;
    }

    if (data) {
        for (auto & [_, buf] : ctxs_bufs) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
        if (ssd_tier) {
            ssd_tier->clear();
        }
    }
}

bool llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if (oasis_enabled) {
        // Validate EVERY affected sequence BEFORE mutating v_cells or OasisKV pools:
        //   1) No occupied cells of seq match [p0, p1) -> no-op
        //   2) All occupied cells of seq match         -> reset ONLY that slot
        //   3) Pure suffix removal (kept pos < p0)     -> truncate ONLY that slot to p0
        //   4) Mid-sequence hole / prefix removal      -> reject without mutating state
        enum class rm_action { NONE, RESET, TRUNCATE };
        std::vector<std::pair<int32_t, rm_action>> actions;

        auto inspect_seq = [&](llama_seq_id sid) -> bool {
            const auto & cells = v_cells[seq_to_stream[sid]];
            bool matched = false;
            bool remains = false;
            llama_pos max_pos_kept = -1;
            for (uint32_t i = 0; i < cells.size(); ++i) {
                if (cells.is_empty(i) || !cells.seq_has(i, sid)) {
                    continue;
                }
                if (cells.pos_in(i, p0, p1)) {
                    matched = true;
                } else {
                    remains = true;
                    max_pos_kept = std::max(max_pos_kept, cells.pos_get(i));
                }
            }
            if (!matched) {
                if (is_oasis_slot_poisoned((int32_t) sid) && p0 == 0 && p1 == std::numeric_limits<llama_pos>::max()) {
                    actions.emplace_back((int32_t) sid, rm_action::RESET);
                }
                return true;
            }
            if ((uint32_t) sid >= n_seq_max) {
                LLAMA_LOG_ERROR("%s: OasisKV seq_rm seq_id %d >= n_seq_max (%u)\n", __func__, sid, n_seq_max);
                return false;
            }
            if (!remains) {
                actions.emplace_back((int32_t) sid, rm_action::RESET);
                return true;
            }
            if (p0 > 0 && max_pos_kept < p0) {
                if (is_oasis_slot_poisoned((int32_t) sid)) {
                    LLAMA_LOG_ERROR("%s: OasisKV cannot truncate poisoned slot %d; clear or reset the slot first\n", __func__, sid);
                    return false;
                }
                actions.emplace_back((int32_t) sid, rm_action::TRUNCATE);
                return true;
            }
            LLAMA_LOG_WARN("%s: OasisKV does not support mid-sequence hole seq_rm(seq=%d, p0=%d, p1=%d); only tail truncation and full slot clear are supported\n",
                    __func__, sid, p0, p1);
            return false;
        };

        if (seq_id >= 0) {
            if (!inspect_seq(seq_id)) {
                return false;
            }
        } else {
            for (uint32_t s = 0; s < n_seq_max; ++s) {
                if (!inspect_seq((llama_seq_id) s)) {
                    return false;
                }
            }
        }

        if (actions.empty()) {
            return true;
        }
        bool apply_ok = true;
        for (const auto & [sid, act] : actions) {
            if (act == rm_action::RESET) {
                if (!oasis_reset_slot(sid)) {
                    apply_ok = false;
                    break;
                }
            } else if (act == rm_action::TRUNCATE) {
                if (!oasis_truncate_slot(sid, (int32_t) p0)) {
                    apply_ok = false;
                    break;
                }
            }
        }
        if (!apply_ok) {
            // Backend failure partway through mutation: invalidate affected slot(s) across both
            // v_cells and OasisKV pools so no partially truncated/desynced state can be reused.
            // Clear host metadata first so a successful fallback reset never leaves stale cells.
            if (seq_id < 0) {
                clear(true);
            } else {
                erase_seq_cells(seq_id);
                oasis_reset_slot((int32_t) seq_id);
            }
            return false;
        }
        // Fall through to standard v_cells / v_heads removal below
    }

    if (seq_id >= 0) {
        auto & cells = v_cells[seq_to_stream[seq_id]];
        auto & head  = v_heads[seq_to_stream[seq_id]];

        const uint32_t new_head = cells.seq_rm(seq_id, p0, p1);

        // If we freed up a slot, set head to it so searching can start there.
        if (new_head != cells.size() && new_head < head) {
            head = new_head;
        }
    } else {
        // match any sequence
        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];
            auto & head  = v_heads[s];

            uint32_t new_head = cells.size();

            for (uint32_t i = 0; i < cells.size(); ++i) {
                if (!cells.pos_in(i, p0, p1)) {
                    continue;
                }

                cells.rm(i);

                if (new_head == cells.size()) {
                    new_head = i;
                }
            }

            // If we freed up a slot, set head to it so searching can start there.
            if (new_head != cells.size() && new_head < head) {
                head = new_head;
            }
        }
    }

    return true;
}

void llama_kv_cache::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id_src >= 0 && (size_t) seq_id_src < seq_to_stream.size());
    GGML_ASSERT(seq_id_dst >= 0 && (size_t) seq_id_dst < seq_to_stream.size());

    const auto s0 = seq_to_stream[seq_id_src];
    const auto s1 = seq_to_stream[seq_id_dst];

    if (oasis_enabled) {
        if (seq_id_src == seq_id_dst) {
            return;
        }
        if ((uint32_t) seq_id_src >= n_seq_max || (uint32_t) seq_id_dst >= n_seq_max) {
            throw std::runtime_error(format("OasisKV seq_cp out of range: src=%d dst=%d n_seq_max=%u",
                    seq_id_src, seq_id_dst, n_seq_max));
        }

        const llama_pos p0_norm = (p0 < 0) ? 0 : p0;
        const llama_pos p1_norm = (p1 < 0) ? std::numeric_limits<llama_pos>::max() : p1;
        if (p0_norm > 0) {
            throw std::runtime_error(format("OasisKV seq_cp requires prefix copy starting at p0=0 (got p0=%d)", p0_norm));
        }

        const auto & src_cells = v_cells[s0];
        llama_pos src_max_pos = -1;
        for (uint32_t i = 0; i < src_cells.size(); ++i) {
            if (!src_cells.is_empty(i) && src_cells.seq_has(i, seq_id_src) && src_cells.pos_in(i, p0_norm, p1_norm)) {
                src_max_pos = std::max(src_max_pos, src_cells.pos_get(i));
            }
        }
        const int32_t copy_len = (src_max_pos < 0) ? 0 : (int32_t) (src_max_pos + 1);

        if (!oasis_copy_slot((int32_t) seq_id_src, (int32_t) seq_id_dst, copy_len)) {
            throw std::runtime_error(format("OasisKV seq_cp(%d -> %d, len=%d) failed",
                    seq_id_src, seq_id_dst, copy_len));
        }

        if (s0 == s1) {
            auto & cells = v_cells[s0];
            // Clear any pre-existing cells of dst before tagging src's copied prefix
            erase_seq_cells(seq_id_dst);
            for (uint32_t i = 0; i < cells.size(); ++i) {
                if (!cells.is_empty(i) && cells.pos_in(i, p0_norm, p1_norm) && cells.seq_has(i, seq_id_src)) {
                    cells.seq_add(i, seq_id_dst);
                }
            }
        } else {
            v_cells[s1].reset();
            for (uint32_t i = 0; i < v_cells[s0].size(); ++i) {
                if (!v_cells[s0].is_empty(i) && v_cells[s0].pos_in(i, p0_norm, p1_norm) && v_cells[s0].seq_has(i, seq_id_src)) {
                    llama_pos pos   = v_cells[s0].pos_get(i);
                    llama_pos shift = v_cells[s0].get_shift(i);
                    llama_kv_cell_ext ext = v_cells[s0].ext_get(i);
                    if (shift != 0) {
                        pos -= shift;
                        assert(pos >= 0);
                    }
                    v_cells[s1].pos_set(i, pos);
                    v_cells[s1].seq_add(i, seq_id_dst);
                    if (shift != 0) {
                        v_cells[s1].pos_add(i, shift);
                    }
                    v_cells[s1].ext_set(i, ext);
                }
            }
            v_heads[s1] = v_heads[s0];
        }
        return;
    }

    if (s0 == s1) {
        // since both sequences are in the same stream, no data copy is necessary
        // we just have to update the cells meta data

        auto & cells = v_cells[s0];

        if (seq_id_src == seq_id_dst) {
            return;
        }

        if (p0 < 0) {
            p0 = 0;
        }

        if (p1 < 0) {
            p1 = std::numeric_limits<llama_pos>::max();
        }

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id_src)) {
                cells.seq_add(i, seq_id_dst);
            }
        }

        return;
    }

    // cross-stream sequence copies require to copy the actual buffer data

    bool is_full = true;

    if (p0 > 0 && p0 + 1 < (int) get_size()) {
        is_full = false;
    }

    if (p1 > 0 && p1 + 1 < (int) get_size()) {
        is_full = false;
    }

    GGML_ASSERT(is_full && "seq_cp() is only supported for full KV buffers");

    // enqueue the copy operation - the buffer copy will be performed during the next update
    sc_info.ssrc.push_back(s0);
    sc_info.sdst.push_back(s1);

    v_cells[s1].reset();
    for (uint32_t i = 0; i < v_cells[s0].size(); ++i) {
        if (v_cells[s0].seq_has(i, seq_id_src)) {
            llama_pos pos   = v_cells[s0].pos_get(i);
            llama_pos shift = v_cells[s0].get_shift(i);

            llama_kv_cell_ext ext = v_cells[s0].ext_get(i);

            if (shift != 0) {
                pos -= shift;
                assert(pos >= 0);
            }

            v_cells[s1].pos_set(i, pos);
            v_cells[s1].seq_add(i, seq_id_dst);

            if (shift != 0) {
                v_cells[s1].pos_add(i, shift);
            }

            v_cells[s1].ext_set(i, ext);
        }
    }

    v_heads[s1] = v_heads[s0];

    //for (uint32_t s = 0; s < n_stream; ++s) {
    //    LLAMA_LOG_WARN("%s: seq %d: min = %d, max = %d\n", __func__, s, v_cells[s].seq_pos_min(s), v_cells[s].seq_pos_max(s));
    //}
}

void llama_kv_cache::seq_keep(llama_seq_id seq_id) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    if (oasis_enabled) {
        if ((uint32_t) seq_id >= n_seq_max) {
            throw std::runtime_error(format("OasisKV seq_keep seq_id %d >= n_seq_max (%u)", seq_id, n_seq_max));
        }
        for (uint32_t s = 0; s < n_seq_max; ++s) {
            if ((llama_seq_id) s != seq_id) {
                oasis_reset_slot((int32_t) s);
                if (n_stream > 1) {
                    v_cells[seq_to_stream[s]].reset();
                    v_heads[seq_to_stream[s]] = 0;
                }
            }
        }
    }

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    uint32_t new_head = cells.size();

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_keep(i, seq_id)) {
            if (new_head == cells.size()) {
                new_head = i;
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != cells.size() && new_head < head) {
        head = new_head;
    }
}

void llama_kv_cache::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_add() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    if (shift == 0) {
        return;
    }

    uint32_t new_head = cells.size();

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over all cells.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            if (cells.pos_add(i, shift)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    // Otherwise we just start the next search from the beginning.
    head = new_head != cells.size() ? new_head : 0;
}

void llama_kv_cache::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_div() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];

    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            cells.pos_div(i, d);
        }
    }
}

llama_pos llama_kv_cache::seq_pos_min(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_min(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_min(seq_id);
}

llama_pos llama_kv_cache::seq_pos_max(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_max(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::memory_breakdown() const {
    if (oasis_enabled) {
        std::map<ggml_backend_buffer_type_t, size_t> ret;
        size_t host_bytes = 0;
        for (const auto & dp : oasis_pools) {
            if (dp && dp->buft) {
                ret[dp->buft] += dp->footprint.gpu_total_bytes;
                host_bytes    += dp->footprint.host_pinned_kv_bytes;
            }
        }
        if (host_bytes > 0) {
            ret[ggml_backend_cpu_buffer_type()] += host_bytes;
        }
        return ret;
    }

    auto ret = ctxs_bufs.memory_breakdown();

    for (const auto & [buft, size] : attn_rot_bufs.memory_breakdown()) {
        ret[buft] += size;
    }

    return ret;
}

llama_memory_context_ptr llama_kv_cache::init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    do {
        if (oasis_enabled) {
            set_oasis_batch_allow_verify(!embd_all);
        }
        std::vector<llama_ubatch> ubatches;
        if (oasis_enabled && n_seq_max > 1) {
            if (!split_oasis_ubatches(balloc, n_ubatch, ubatches, /*n_rs_tail =*/ 0, /*allow_verify =*/ !embd_all)) {
                break;
            }
        } else {
            if (oasis_enabled && is_oasis_slot_poisoned(0)) {
                LLAMA_LOG_ERROR("%s: OasisKV slot 0 is poisoned after an earlier backend failure; clear or reset the cache before reuse\n", __func__);
                break;
            }
            balloc.split_reset();

            while (true) {
                auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch) : embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, true, 0);

                if (ubatch.n_tokens == 0) {
                    break;
                }

                ubatches.push_back(std::move(ubatch)); // NOLINT
            }

            if (balloc.get_n_used() < balloc.get_n_tokens()) {
                // failed to find a suitable split
                break;
            }
        }

        auto sinfos = prepare(ubatches);
        if (sinfos.empty()) {
            break;
        }

        return std::make_unique<llama_kv_cache_context>(
                this, std::move(sinfos), std::move(ubatches));
    } while (false);

    return std::make_unique<llama_kv_cache_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache::init_full() {
    return std::make_unique<llama_kv_cache_context>(this);
}

llama_memory_context_ptr llama_kv_cache::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(optimize);

    bool do_shift = get_has_shift();

    return std::make_unique<llama_kv_cache_context>(this, lctx, do_shift, std::move(sc_info));
}

llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(const std::vector<llama_ubatch> & ubatches) {
    if (oasis_enabled) {
        for (const auto & ubatch : ubatches) {
            if (ubatch.n_seqs_unq > 0 && ubatch.seq_id_unq) {
                for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                    const llama_seq_id sid = ubatch.seq_id_unq[s];
                    if (is_oasis_slot_poisoned((int32_t) sid)) {
                        LLAMA_LOG_ERROR("%s: OasisKV slot %d is poisoned after an earlier backend failure; clear or reset the slot before reuse\n",
                                __func__, sid);
                        return {};
                    }
                }
            } else if (is_oasis_slot_poisoned(0)) {
                LLAMA_LOG_ERROR("%s: OasisKV slot 0 is poisoned after an earlier backend failure; clear or reset the cache before reuse\n", __func__);
                return {};
            }
        }
    }

    llama_kv_cache::slot_info_vec_t res;

    struct state_t {
        slot_info sinfo; // slot info for the ubatch

        std::vector<uint32_t> v_heads_old; // old positions of the heads, before placing the ubatch

        std::vector<llama_kv_cells> v_cells; // copy of the old cells, before placing the ubatch
    };

    // remember the old state of the cells so we can restore it in the end
    std::vector<state_t> states;

    bool success = true;

    for (const auto & ubatch : ubatches) {
        // only find a suitable slot for the ubatch. don't modify the cells yet
        const auto sinfo_new = find_slot(ubatch, false);
        if (sinfo_new.empty()) {
            success = false;
            break;
        }

        // remember the position that we found
        res.push_back(sinfo_new);

        // store the old state of the cells in the recovery stack
        {
            state_t state = { sinfo_new, v_heads, {} };

            for (uint32_t s = 0; s < sinfo_new.n_stream(); ++s) {
                auto & cells = v_cells[sinfo_new.strm[s]];

                state.v_cells.push_back(cells.cp(sinfo_new.idxs[s]));
            }

            states.push_back(std::move(state));
        }

        // now emplace the ubatch
        apply_ubatch(sinfo_new, ubatch);
    }

    GGML_ASSERT(!states.empty() || !success);

    // iterate backwards and restore the cells to their original state
    for (auto it = states.rbegin(); it != states.rend(); ++it) {
        const auto & sinfo = it->sinfo;

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            auto & cells = v_cells[sinfo.strm[s]];
            auto & head  = v_heads[sinfo.strm[s]];

            cells.set(sinfo.idxs[s], it->v_cells[s]);
            head = it->v_heads_old[s];
        }
    }

    if (!success) {
        return {};
    }

    return res;
}

bool llama_kv_cache::update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    bool updated = false;

    auto * sched = lctx->get_sched();

    if (!sc_info.empty()) {
        assert(n_stream > 1 && "stream copy should never happen with a single stream");

        llama_synchronize(lctx);

        const size_t n_copy = sc_info.ssrc.size();

        for (size_t i = 0; i < n_copy; ++i) {
            const auto ssrc = sc_info.ssrc[i];
            const auto sdst = sc_info.sdst[i];

            assert(ssrc < n_stream);
            assert(sdst < n_stream);

            LLAMA_LOG_DEBUG("%s: copying KV buffer: stream %d to stream %d\n", __func__, ssrc, sdst);

            assert(ssrc != sdst);

            for (uint32_t il = 0; il < layers.size(); ++il) {
                const auto & layer = layers[il];

                ggml_backend_tensor_copy(layer.k_stream[ssrc], layer.k_stream[sdst]);

                if (layer.v_stream[ssrc]) {
                    ggml_backend_tensor_copy(layer.v_stream[ssrc], layer.v_stream[sdst]);
                }
            }
        }
    }

    if (do_shift) {
        if (!get_can_shift()) {
            GGML_ABORT("The current KV cache / model configuration does not support K-shift");
        }

        LLAMA_LOG_DEBUG("%s: applying K-shift\n", __func__);

        // apply K-shift if needed
        if (hparams.rope_type != LLAMA_ROPE_TYPE_NONE &&
                std::any_of(layers.begin(), layers.end(), [&](const auto & layer) {
                    return hparams.has_rope(layer.il);
                })) {
            ggml_backend_sched_reset(sched);

            auto * res = lctx->get_gf_res_reserve();

            res->reset();

            auto * gf = build_graph_shift(res, lctx);
            if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                LLAMA_LOG_ERROR("%s: failed to allocate compute graph for K-shift\n", __func__);
                return updated;
            }

            res->set_inputs(nullptr);

            if (lctx->graph_compute(gf, false) != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: failed to compute K-shift\n", __func__);
                return updated;
            }

            updated = true;
        }

        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];

            cells.reset_shift();
        }
    }

    return updated;
}

llama_kv_cache::slot_info llama_kv_cache::find_slot(const llama_ubatch & ubatch, bool cont) const {

    if (debug > 0) {
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const auto seq_id = ubatch.seq_id_unq[s];
            const auto stream_id = seq_to_stream[seq_id];
            const auto & cells = v_cells[stream_id];
            const uint32_t head_cur = v_heads[stream_id];

            LLAMA_LOG_DEBUG("%s: stream[%d], n = %5d, used = %5d, head = %5d, size = %5d, n_swa = %5d\n",
                    __func__, stream_id, cells.used_max_p1(), cells.get_used(), head_cur, get_size(), n_swa);

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    if (cells.is_empty(i)) {
                        ss += '.';
                    } else {
                        assert(cells.seq_count(i) >= 1);

                        if (cells.seq_count(i) == 1) {
                            ss += std::to_string(cells.seq_get(i));
                        } else {
                            ss += 'M';
                        }
                    }
                    if (i%256 == 255) {
                        ss += " *";
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    std::string cur;
                    if (cells.is_empty(i)) {
                        cur = '.';
                    } else {
                        cur = std::to_string(cells.pos_get(i));
                    }
                    const int n = cur.size();
                    for (int j = 0; j < 5 - n; ++j) {
                        cur += ' ';
                    }
                    ss += cur;
                    if (i%256 == 255) {
                        ss += " *";
                    }
                    if (i%64 == 63) {
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (cells.seq_pos_min(s) < 0) {
                    continue;
                }

                LLAMA_LOG_DEBUG("%s: stream[%d] min[%d] = %5d, max[%d] = %5d\n", __func__, stream_id, s, cells.seq_pos_min(s), s, cells.seq_pos_max(s));
            }
        }
    }

    uint32_t n_tokens = ubatch.n_tokens;
    uint32_t n_seqs   = 1;

    if (n_stream > 1) {
        GGML_ASSERT(n_tokens % ubatch.n_seqs_unq == 0);

        n_seqs   = ubatch.n_seqs_unq;
        n_tokens = n_tokens / n_seqs;
    }

    slot_info res = {
        /*.s0   =*/ LLAMA_MAX_SEQ,
        /*.s1   =*/ 0,
        /*.strm =*/ { },
        /*.idxs =*/ { },
    };

    res.resize(n_seqs);

    for (uint32_t s = 0; s < n_seqs; ++s) {
        const auto seq_id = ubatch.seq_id_unq[s];

        if (n_stream > 1) {
            GGML_ASSERT(ubatch.n_seq_id[s*n_tokens]    == 1);
            GGML_ASSERT(ubatch.seq_id  [s*n_tokens][0] == seq_id);
        }

        res.s0 = std::min<uint32_t>(res.s0, seq_to_stream[seq_id]);
        res.s1 = std::max<uint32_t>(res.s1, seq_to_stream[seq_id]);

        res.strm[s] = seq_to_stream[seq_id];
        res.idxs[s].reserve(n_tokens);

        const auto & cells = v_cells[seq_to_stream[seq_id]];

        uint32_t head_cur = v_heads[seq_to_stream[seq_id]];

        // if we have enough unused cells before the current head ->
        //   better to start searching from the beginning of the cache, hoping to fill it
        if (head_cur > cells.get_used() + 2*n_tokens) {
            head_cur = 0;
        }

        if (n_tokens > cells.size()) {
            LLAMA_LOG_ERROR("%s: n_tokens = %d > size = %u\n", __func__, n_tokens, cells.size());
            return { };
        }

        uint32_t n_tested = 0;

        // for continuous slots, we test that all tokens in the ubatch fit, starting from the current head
        // for non-continuous slots, we test the tokens one by one
        const uint32_t n_test = cont ? n_tokens : 1;

        while (true) {
            if (head_cur + n_test > cells.size()) {
                n_tested += cells.size() - head_cur;
                head_cur = 0;
                continue;
            }

            for (uint32_t i = 0; i < n_test; i++) {
                const auto idx = head_cur;

                head_cur++;
                n_tested++;

                //const llama_pos    pos    = ubatch.pos[i];
                //const llama_seq_id seq_id = ubatch.seq_id[i][0];

                // can we use this cell? either:
                //  - the cell is empty
                //  - the cell is occupied only by one sequence:
                //    - (disabled) mask causally, if the sequence is the same as the one we are inserting
                //    - mask SWA, using current max pos for that sequence in the cache
                //                always insert in the cell with minimum pos
                //  - the cell is shared by several sequences (e.g. after llama_memory_seq_cp in a unified cache):
                //    - mask SWA, the cell must be masked for all of its sequences
                bool can_use = cells.is_empty(idx);

                if (!can_use && cells.seq_count(idx) == 1) {
                    const llama_pos pos_cell = cells.pos_get(idx);

                    // (disabled) causal mask
                    // note: it's better to purge any "future" tokens beforehand
                    //if (cells.seq_has(idx, seq_id)) {
                    //    can_use = pos_cell >= pos;
                    //}

                    if (!can_use) {
                        const llama_seq_id seq_id_cell = cells.seq_get(idx);

                        // SWA mask
                        if (llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                            can_use = true;
                        }
                    }
                } else if (!can_use && n_swa > 0 && swa_type != LLAMA_SWA_TYPE_NONE) {
                    const llama_pos pos_cell = cells.pos_get(idx);
                    const auto &    seq_set  = cells.seq_get_all(idx);

                    // SWA mask
                    can_use = true;

                    for (uint32_t seq_id_cell = 0; seq_id_cell < LLAMA_MAX_SEQ; ++seq_id_cell) {
                        if (seq_set.test(seq_id_cell) &&
                            !llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                            can_use = false;
                            break;
                        }
                    }
                }

                if (can_use) {
                    res.idxs[s].push_back(idx);
                } else {
                    if (cont) {
                        break;
                    }
                }
            }

            if (res.idxs[s].size() == n_tokens) {
                break;
            }

            if (cont) {
                res.idxs[s].clear();
            }

            if (n_tested >= cells.size()) {
                //LLAMA_LOG_ERROR("%s: failed to find a slot for %d tokens\n", __func__, n_tokens);
                return { };
            }
        }

        // we didn't find a suitable slot - return empty result
        if (res.idxs[s].size() < n_tokens) {
            return { };
        }
    }

    assert(res.s1 >= res.s0);

    return res;
}

void llama_kv_cache::apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    // keep track of the max sequence position that we would overwrite with this ubatch
    // for non-SWA cache, this would be always empty
    llama_seq_id seq_pos_max_rm[LLAMA_MAX_SEQ];
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        seq_pos_max_rm[s] = -1;
    }

    assert(ubatch.n_tokens == sinfo.n_stream()*sinfo.size());

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
            const uint32_t i = s*sinfo.size() + ii;

            auto & cells = v_cells[sinfo.strm[s]];

            const auto idx = sinfo.idxs[s][ii];

            if (!cells.is_empty(idx)) {
                // the cell can be shared by several sequences (see find_slot)
                const auto &    seq_set = cells.seq_get_all(idx);
                const llama_pos pos     = cells.pos_get(idx);

                for (uint32_t seq_id = 0; seq_id < LLAMA_MAX_SEQ; ++seq_id) {
                    if (seq_set.test(seq_id)) {
                        seq_pos_max_rm[seq_id] = std::max(seq_pos_max_rm[seq_id], pos);
                    }
                }

                cells.rm(idx);
            }

            cells.pos_set(idx, ubatch.pos[i]);

            if (ubatch.is_pos_2d() || ubatch.token || hparams.ple_n_heads > 0) {
                llama_kv_cell_ext ext;

                if (ubatch.is_pos_2d()) {
                    ext.x = ubatch.pos[i + ubatch.n_tokens*2];
                    ext.y = ubatch.pos[i + ubatch.n_tokens];
                }

                const bool is_embd = !ubatch.token || (ubatch.is_mixed() && ubatch.type[i]);

                if (!is_embd) {
                    ext.tok = ubatch.token[i];
                } else if (hparams.ple_n_heads > 0) {
                    // embd batch (multimodal input) has no token ids, need to pad it with the correct ID for PLE layers
                    // TODO @ngxson : check if we can do the same as gemma 3n / gemma 4
                    ext.tok = hparams.ple_embd_token;
                }

                cells.ext_set(idx, ext);
            }

            for (int32_t s = 0; s < ubatch.n_seq_id[i]; s++) {
                cells.seq_add(idx, ubatch.seq_id[i][s]);
            }
        }
    }

    // note: we want to preserve the invariant that all positions between [pos_min, pos_max] for each sequence
    //       will be present in the cache. so we have to purge any position which is less than those we would overwrite
    //       ref: https://github.com/ggml-org/llama.cpp/pull/13746#issuecomment-2916057092
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (seq_pos_max_rm[s] == -1) {
            continue;
        }

        GGML_ASSERT(s < seq_to_stream.size());

        auto & cells = v_cells[seq_to_stream[s]];

        if (cells.seq_pos_min(s) <= seq_pos_max_rm[s]) {
            LLAMA_LOG_DEBUG("%s: purging positions [%d, %d] of sequence %d from KV cache\n",
                    __func__, cells.seq_pos_min(s), seq_pos_max_rm[s], s);

            seq_rm(s, cells.seq_pos_min(s), seq_pos_max_rm[s] + 1);
        }
    }

    // move the head at the end of the slot
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & head = v_heads[sinfo.strm[s]];

        head = sinfo.idxs[s].back() + 1;
    }
}

bool llama_kv_cache::get_can_shift() const {
    if (oasis_enabled || kv_ssd_enabled) {
        return false;
    }
    // Step35 uses per-layer RoPE dims; K-shift assumes a single global n_rot.
    if (model.arch == LLM_ARCH_STEP35) {
        return false;
    }
    if (hparams.n_pos_per_embd() > 1) {
        return false;
    }
    return true;
}

uint32_t llama_kv_cache::get_size() const {
    const auto & cells = v_cells[seq_to_stream[0]];

    return cells.size();
}

uint32_t llama_kv_cache::get_n_seq_max() const {
    return n_seq_max;
}

uint32_t llama_kv_cache::get_n_stream() const {
    return n_stream;
}

bool llama_kv_cache::get_has_shift() const {
    bool result = false;

    for (uint32_t s = 0; s < n_stream; ++s) {
        result |= v_cells[s].get_has_shift();
    }

    return result;
}

ggml_type llama_kv_cache::type_k() const {
    return (!layers.empty() && layers[0].k) ? layers[0].k->type : type_k_val;
}

ggml_type llama_kv_cache::type_v() const {
    return (!layers.empty() && layers[0].v) ? layers[0].v->type : type_v_val;
}

std::vector<uint32_t> llama_kv_cache::get_layer_ids() const {
    std::vector<uint32_t> res;
    res.reserve(layers.size());

    for (const auto & layer : layers) {
        res.push_back(layer.il);
    }

    return res;
}

ggml_tensor * llama_kv_cache::get_k_storage(int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k;
}

const llama_kv_cells & llama_kv_cache::get_cells(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return v_cells[seq_to_stream[seq_id]];
}

uint32_t llama_kv_cache::get_stream(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return seq_to_stream[seq_id];
}

uint32_t llama_kv_cache::get_n_kv(const slot_info & sinfo) const {
    if (oasis_enabled) {
        return (uint32_t) oasis_hot_kv_len;
    }

    uint32_t result = 0;

    // pad the n_kv value so that the graph remains constant across batches and can be reused
    // note: this also helps some backends with performance (f.ex https://github.com/ggml-org/llama.cpp/pull/16812#issuecomment-3455112220)
    const uint32_t n_pad = 256;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const auto & cells = v_cells[sinfo.strm[s]];

        result = std::max(std::min(cells.size(), std::max(n_pad, GGML_PAD(cells.used_max_p1(), n_pad))), result);
    }

    return result;
}

uint32_t llama_kv_cache::get_n_kv_slices(const llama_ubatch & ubatch) {
    if (ubatch.n_seqs_unq == 1) {
        return 1;
    }

    // each sequence set of an equal split is a single sequence
    if (ubatch.equal_seqs() && ubatch.n_seqs == ubatch.n_seqs_unq) {
        return ubatch.n_seqs;
    }

    // runs of equal length with a single sequence each, f.ex. one token per sequence or the drafts of several slots
    // there are n_seqs_unq runs, so each run has a different sequence
    if (ubatch.n_tokens % ubatch.n_seqs_unq == 0) {
        const uint32_t n_tps = ubatch.n_tokens/ubatch.n_seqs_unq;

        bool is_runs = true;
        for (uint32_t i = 0; i < ubatch.n_tokens && is_runs; ++i) {
            is_runs = ubatch.n_seq_id[i] == 1 && ubatch.seq_id[i][0] == ubatch.seq_id[i - i%n_tps][0];
        }

        if (is_runs) {
            return ubatch.n_seqs_unq;
        }
    }

    // cannot split into per-sequence slices - a single slice over the cells of all the sequences of the ubatch
    return 1;
}

// per slice: the sequences whose cells form the list of the slice and the min position of the cells that are not masked by the SWA
static std::vector<llama_kv_rows_slice> get_kv_rows_slices(const llama_ubatch & ubatch, uint32_t n_slices, uint32_t n_swa, llama_swa_type swa_type) {
    std::vector<llama_kv_rows_slice> res(n_slices);

    if (n_slices == 1) {
        res[0].seq_ids.assign(ubatch.seq_id_unq, ubatch.seq_id_unq + ubatch.n_seqs_unq);
    } else {
        const uint32_t n_tps = ubatch.n_tokens/n_slices;

        for (uint32_t s = 0; s < n_slices; ++s) {
            res[s].seq_ids = { ubatch.seq_id[s*n_tps][0] };
        }
    }

    // the cells below these positions are masked by the SWA for all tokens of the slice
    // only for SWA types that mask more cells as the token position grows
    if (n_swa == 0 || (swa_type != LLAMA_SWA_TYPE_STANDARD && swa_type != LLAMA_SWA_TYPE_CHUNKED)) {
        return res;
    }

    const uint32_t n_tps = ubatch.n_tokens/n_slices;

    for (uint32_t s = 0; s < n_slices; ++s) {
        llama_pos p = ubatch.pos[s*n_tps];
        for (uint32_t i = 1; i < n_tps; ++i) {
            p = std::min(p, ubatch.pos[s*n_tps + i]);
        }

        res[s].p_min = swa_type == LLAMA_SWA_TYPE_STANDARD ? p - (llama_pos) n_swa + 1 : (p/(llama_pos) n_swa)*(llama_pos) n_swa;
    }

    return res;
}

uint32_t llama_kv_cache::get_n_kv_rows(const llama_ubatch & ubatch) const {
    if (oasis_enabled) {
        return 0;
    }
    if (n_stream != 1) {
        return 0;
    }

    const uint32_t n_slices = get_n_kv_slices(ubatch);

    const auto & cells = v_cells[0];

    const uint32_t n_pad_cur = 256;

    uint32_t n_max = 0;

    const auto slices = get_kv_rows_slices(ubatch, n_slices, n_swa, swa_type);

    for (uint32_t s = 0; s < n_slices; ++s) {
        // a cell shared by several sequences of the slice is counted once per sequence, an upper bound is enough
        uint32_t n = 0;
        for (const llama_seq_id seq_id : slices[s].seq_ids) {
            n += slices[s].p_min < 0 ? cells.seq_n_cells(seq_id) : cells.seq_n_cells(seq_id, slices[s].p_min);
        }

        n_max = std::max(n_max, std::min(n, cells.used_max_p1()));
    }

    // pad like n_kv so that the graph can be reused
    // never 0, it means that kv_rows are not used (f.ex. the sequences have no cells yet in a cache that shares the cells of another one)
    return std::min(std::max(n_pad_cur, GGML_PAD(n_max, n_pad_cur)), get_size());
}

ggml_tensor * llama_kv_cache::get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * k = layers[ikv].k;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_k_gqa = k->ne[0];

    assert(n_embd_k_gqa == hparams.n_embd_k_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    return ggml_view_4d(ctx, k,
            hparams.n_embd_head_k(il), hparams.n_head_kv(il), n_kv, ns,
            ggml_row_size(k->type, hparams.n_embd_head_k(il)),
            ggml_row_size(k->type, n_embd_k_gqa),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_v_gqa = v->ne[0];

    // [TAG_V_CACHE_VARIABLE]
    assert(n_embd_v_gqa >= hparams.n_embd_v_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    if (!v_trans) {
        // note: v->nb[1] <= v->nb[2]
        return ggml_view_4d(ctx, v,
                hparams.n_embd_head_v(il), hparams.n_head_kv(il), n_kv, ns,
                ggml_row_size(v->type, hparams.n_embd_head_v(il)),          // v->nb[1]
                ggml_row_size(v->type, n_embd_v_gqa),                   // v->nb[2]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size),           // v->nb[3]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size)*sinfo.s0);
    }

    // note: v->nb[1] > v->nb[2]
    return ggml_view_4d(ctx, v,
            n_kv, hparams.n_head_kv(il), hparams.n_embd_head_v(il), ns,
            ggml_row_size(v->type, kv_size*hparams.n_embd_head_v(il)),  // v->nb[1]
            ggml_row_size(v->type, kv_size),                        // v->nb[2]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa),           // v->nb[3]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_k_scale(int32_t il) const {
    if (!ggml_needs_scale(type_k())) {
        return nullptr;
    }

    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k_scale;
}

ggml_tensor * llama_kv_cache::get_v_scale(int32_t il) const {
    if (!ggml_needs_scale(type_v())) {
        return nullptr;
    }

    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].v_scale;
}

ggml_tensor * llama_kv_cache::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    ggml_tensor * k = layers[ikv].k;

    const int64_t n_embd_head = k_cur->ne[0];
    const int64_t n_head      = k_cur->ne[1];
    const int64_t n_tokens    = k_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    // TODO: add ggml helper function for this?
    GGML_ASSERT(ggml_row_size(k_cur->type, n_embd_head) == k_cur->nb[1]);

    k_cur = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, k_cur->nb[2], 0);

    const int64_t n_stream = k->ne[2];

    if (n_stream > 1) {
        const int64_t kv_size = get_size();

        assert(n_embd_gqa == k->ne[0]);
        assert(kv_size    == k->ne[1]);

        // merge the buffer across all streams because the idxs are global
        k = ggml_reshape_2d(ctx, k, n_embd_gqa, kv_size*n_stream);
    }

    // store the current K values into the cache
    return ggml_set_rows(ctx, k, k_cur, k_idxs);
}

ggml_tensor * llama_kv_cache::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    const int64_t n_embd_head = v_cur->ne[0];
    const int64_t n_head      = v_cur->ne[1];
    const int64_t n_tokens    = v_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    GGML_ASSERT(ggml_row_size(v_cur->type, n_embd_head) == v_cur->nb[1]);

    const int64_t n_stream = v->ne[2];

    // take this branch when FA is enabled (the V cache is not transposed)
    if (!v_trans) {
        v_cur = ggml_view_2d(ctx, v_cur, n_embd_gqa, n_tokens, v_cur->nb[2], 0);

        if (n_stream > 1) {
            const int64_t kv_size = get_size();

            assert(n_embd_gqa == v->ne[0]);
            assert(kv_size    == v->ne[1]);

            // merge the buffer across all streams because the idxs are global
            v = ggml_reshape_2d(ctx, v, n_embd_gqa, kv_size*n_stream);
        }

        return ggml_set_rows(ctx, v, v_cur, v_idxs);
    }

    if (ggml_row_size(v_cur->type, n_embd_gqa) == v_cur->nb[2]) {
        // we can merge dims 0, 1 and 2
        v_cur = ggml_reshape_2d(ctx, v_cur, n_embd_gqa, n_tokens);
    } else {
        // otherwise -> make a copy to get contiguous data
        v_cur = ggml_cont_2d   (ctx, v_cur, n_embd_gqa, n_tokens);
    }

    // [TAG_V_CACHE_VARIABLE]
    if (n_embd_gqa < v->ne[0]) {
        v_cur = ggml_pad(ctx, v_cur, v->ne[0] - n_embd_gqa, 0, 0, 0);
    }

    // in this branch the v_idxs are constructed in such a way that each row is a single head element
    ggml_tensor * v_view = ggml_reshape_2d(ctx, v, 1, ggml_nelements(v));

    v_cur = ggml_reshape_2d(ctx, v_cur, 1, ggml_nelements(v_cur));

    return ggml_set_rows(ctx, v_view, v_cur, v_idxs);
}

bool llama_kv_cache::is_oasis_layer(int32_t il) const {
    return oasis_enabled && oasis_layers.find(il) != oasis_layers.end();
}

bool llama_kv_cache::is_oasis_shared_layer(int32_t il) const {
    if (!oasis_enabled) {
        return false;
    }
    auto it = oasis_layers.find(il);
    return it != oasis_layers.end() && it->second->kv_source_il >= 0;
}

bool llama_kv_cache::can_oasis_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    if (!oasis_enabled || other) {
        return true;
    }
    if (p0 < 0) {
        p0 = 0;
    }
    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }
    auto check_seq = [&](llama_seq_id sid) -> bool {
        if (sid < 0 || (size_t) sid >= seq_to_stream.size()) {
            return false;
        }
        const auto & cells = v_cells[seq_to_stream[sid]];
        bool matched = false;
        bool remains = false;
        llama_pos max_pos_kept = -1;
        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (cells.is_empty(i) || !cells.seq_has(i, sid)) {
                continue;
            }
            if (cells.pos_in(i, p0, p1)) {
                matched = true;
            } else {
                remains = true;
                max_pos_kept = std::max(max_pos_kept, cells.pos_get(i));
            }
        }
        if (!matched) {
            return true;
        }
        if ((uint32_t) sid >= n_seq_max) {
            return false;
        }
        if (!remains) {
            return true;
        }
        return (p0 > 0 && max_pos_kept < p0 && !is_oasis_slot_poisoned((int32_t) sid));
    };

    if (seq_id >= 0) {
        return check_seq(seq_id);
    }
    for (uint32_t s = 0; s < n_seq_max; ++s) {
        if (!check_seq((llama_seq_id) s)) {
            return false;
        }
    }
    return true;
}

bool llama_kv_cache::split_oasis_ubatches(
        llama_batch_allocr & balloc,
        uint32_t n_ubatch,
        std::vector<llama_ubatch> & out_ubatches,
        uint32_t n_rs_tail,
        bool allow_verify) const {
    const auto & batch = balloc.get_batch();
    if (batch.n_tokens <= 0 || n_ubatch == 0) {
        return false;
    }
    if (n_rs_tail > 0 && n_ubatch < n_rs_tail) {
        LLAMA_LOG_ERROR("%s: n_ubatch (%u) is smaller than required recurrent rollback tail (%u)\n",
                __func__, n_ubatch, n_rs_tail);
        return false;
    }

    // Validate all tokens have single seq_id in [0, n_seq_max), record sequence order & counts,
    // and detect pure 1-token decode vs equal-length multi-slot verify batches.
    std::vector<uint32_t> seq_counts(n_seq_max, 0);
    std::vector<uint32_t> seq_order;
    bool has_multi_tok_seq = false;
    bool all_output_and_pos_gt0 = (batch.logits != nullptr && batch.pos != nullptr);
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        if (!batch.n_seq_id || batch.n_seq_id[i] != 1 || !batch.seq_id || !batch.seq_id[i]) {
            LLAMA_LOG_ERROR("%s: OasisKV does not support coupled multi-sequence tokens (token %d has n_seq_id=%d); use seq_cp to share prefixes across slots\n",
                    __func__, i, batch.n_seq_id ? batch.n_seq_id[i] : 0);
            return false;
        }
        const llama_seq_id sid = batch.seq_id[i][0];
        if (sid < 0 || (uint32_t) sid >= n_seq_max) {
            LLAMA_LOG_ERROR("%s: OasisKV seq_id %d out of range [0, %u)\n", __func__, sid, n_seq_max);
            return false;
        }
        if (is_oasis_slot_poisoned((int32_t) sid)) {
            LLAMA_LOG_ERROR("%s: OasisKV slot %d is poisoned after an earlier backend failure; clear or reset the slot before reuse\n",
                    __func__, sid);
            return false;
        }
        if (seq_counts[(uint32_t) sid] == 0u) {
            seq_order.push_back((uint32_t) sid);
        }
        if (++seq_counts[(uint32_t) sid] > 1u) {
            has_multi_tok_seq = true;
        }
        if (all_output_and_pos_gt0 && (batch.logits[i] == 0 || batch.pos[i] <= 0)) {
            all_output_and_pos_gt0 = false;
        }
    }

    bool is_equal_verify_batch = false;
    if (allow_verify && has_multi_tok_seq && all_output_and_pos_gt0 && !seq_order.empty() &&
        seq_order.size() <= (size_t) GGML_OASISKV_MAX_BATCH_SLOTS) {
        const uint32_t k0 = seq_counts[seq_order[0]];
        if (k0 >= 2u && k0 <= (uint32_t) GGML_OASISKV_MAX_VERIFY_TOKENS &&
            seq_order.size() * (size_t) k0 <= (size_t) n_ubatch) {
            is_equal_verify_batch = true;
            for (uint32_t sid : seq_order) {
                if (seq_counts[sid] != k0) {
                    is_equal_verify_batch = false;
                    break;
                }
            }
        }
    }

    balloc.split_reset();
    out_ubatches.clear();

    const bool unified = (n_stream == 1);
    if (!has_multi_tok_seq && n_ubatch > 1) {
        // Pure 1-token-per-distinct-slot decode batch -> batched multi-slot decode via split_equal.
        // Note: upstream split_equal breaks on `cur_seq_set.size() > n_ubatch` after pushing,
        // so pass `n_ubatch - 1` when remaining pure-decode tokens exceed `n_ubatch` to keep ubatch.n_tokens <= n_ubatch.
        while (true) {
            const uint32_t remaining = (uint32_t) batch.n_tokens - balloc.get_n_used();
            if (remaining == 0) {
                break;
            }
            const uint32_t eq_limit = (remaining > n_ubatch) ? (n_ubatch - 1u) : n_ubatch;
            llama_ubatch ubatch = balloc.split_equal(eq_limit, /*sequential =*/ !unified, 0);
            if (ubatch.n_tokens == 0) {
                break;
            }
            out_ubatches.push_back(std::move(ubatch)); // NOLINT
        }
    } else if (is_equal_verify_batch) {
        // Equal-length multi-slot verify batch that fits cleanly in n_ubatch without splitting any sequence.
        while (true) {
            llama_ubatch ubatch = balloc.split_equal(n_ubatch, /*sequential =*/ !unified, 0);
            if (ubatch.n_tokens == 0) {
                break;
            }
            out_ubatches.push_back(std::move(ubatch)); // NOLINT
        }
    } else {
        // Prefill, mixed prefill+decode, or overflow verify: drain one sequence at a time while
        // keeping the trailing n_rs_tail tokens of each sequence inside the same ubatch.
        for (uint32_t sid : seq_order) {
            uint32_t rem = seq_counts[sid];
            while (rem > 0) {
                uint32_t cap = n_ubatch;
                if (rem <= n_ubatch) {
                    cap = rem;
                } else if (n_rs_tail > 0 && rem - n_ubatch < n_rs_tail) {
                    cap = rem - n_rs_tail;
                }
                if (cap == 0) {
                    return false;
                }
                llama_ubatch ubatch = balloc.split_seq(cap);
                if (ubatch.n_tokens != cap) {
                    return false;
                }
                rem -= ubatch.n_tokens;
                out_ubatches.push_back(std::move(ubatch)); // NOLINT
            }
        }
    }

    return balloc.get_n_used() == balloc.get_n_tokens() && !out_ubatches.empty();
}

bool llama_kv_cache::is_oasis_decode_ubatch(const llama_ubatch & ubatch) const {
    if (!oasis_enabled || ubatch.n_tokens == 0) {
        return false;
    }
    if (ubatch.n_tokens == 1) {
        return true;
    }
    return ubatch.n_seqs_unq == ubatch.n_tokens && ubatch.n_tokens <= n_seq_max;
}

static bool extract_oasis_verify_sig(
        const llama_ubatch & ubatch,
        uint32_t n_seq_max,
        int32_t * out_slots,
        int32_t * out_start_positions,
        int32_t * out_b_seq,
        int32_t * out_k_tok) {
    if (ubatch.n_tokens < 2 || ubatch.n_seqs_unq == 0 ||
        ubatch.n_seqs_unq > n_seq_max || ubatch.n_seqs_unq > GGML_OASISKV_MAX_BATCH_SLOTS ||
        !ubatch.pos || !ubatch.seq_id || !ubatch.n_seq_id || !ubatch.output) {
        return false;
    }
    const uint32_t b_seq = ubatch.n_seqs_unq;
    if (ubatch.n_tokens % b_seq != 0) {
        return false;
    }
    const uint32_t k_tok = ubatch.n_tokens / b_seq;
    if (k_tok < 2u || k_tok > (uint32_t) GGML_OASISKV_MAX_VERIFY_TOKENS) {
        return false;
    }
    bool seen[GGML_OASISKV_MAX_BATCH_SLOTS] = {};
    for (uint32_t b = 0; b < b_seq; ++b) {
        const uint32_t i0 = b * k_tok;
        if (ubatch.n_seq_id[i0] != 1 || !ubatch.seq_id[i0]) {
            return false;
        }
        const int32_t sid = (int32_t) ubatch.seq_id[i0][0];
        if (sid < 0 || (uint32_t) sid >= n_seq_max || sid >= GGML_OASISKV_MAX_BATCH_SLOTS) {
            return false;
        }
        if (seen[sid]) {
            return false;
        }
        seen[sid] = true;
        const llama_pos p0 = ubatch.pos[i0];
        if (p0 <= 0) {
            return false;
        }
        for (uint32_t t = 0; t < k_tok; ++t) {
            const uint32_t idx = i0 + t;
            if (ubatch.n_seq_id[idx] != 1 || !ubatch.seq_id[idx] || (int32_t) ubatch.seq_id[idx][0] != sid) {
                return false;
            }
            if (ubatch.pos[idx] != p0 + (llama_pos) t) {
                return false;
            }
            if (ubatch.output[idx] == 0) {
                return false;
            }
        }
        if (out_slots) {
            out_slots[b] = sid;
        }
        if (out_start_positions) {
            out_start_positions[b] = (int32_t) p0;
        }
    }
    if (out_b_seq) {
        *out_b_seq = (int32_t) b_seq;
    }
    if (out_k_tok) {
        *out_k_tok = (int32_t) k_tok;
    }
    return true;
}

bool llama_kv_cache::is_oasis_verify_ubatch(const llama_ubatch & ubatch) const {
    if (!oasis_enabled || !oasis_batch_allow_verify || is_oasis_decode_ubatch(ubatch)) {
        return false;
    }
    return extract_oasis_verify_sig(ubatch, n_seq_max, nullptr, nullptr, nullptr, nullptr);
}

static void extract_oasis_decode_sig(
        const llama_ubatch & ubatch,
        uint32_t n_seq_max,
        int32_t * out_slots,
        int32_t * out_positions,
        bool * out_contiguous,
        int32_t * out_start_slot) {
    const uint32_t n_tok = ubatch.n_tokens;
    bool contiguous = true;
    int32_t start_slot = 0;
    for (uint32_t i = 0; i < n_tok; ++i) {
        int32_t sid = (int32_t) i;
        if (ubatch.seq_id && ubatch.seq_id[i] && ubatch.n_seq_id && ubatch.n_seq_id[i] > 0) {
            sid = (int32_t) ubatch.seq_id[i][0];
        }
        GGML_ASSERT(sid >= 0 && (uint32_t) sid < n_seq_max);
        if (i == 0) {
            start_slot = sid;
        } else if (sid != start_slot + (int32_t) i) {
            contiguous = false;
        }
        if (out_slots) {
            out_slots[i] = sid;
        }
        if (out_positions) {
            out_positions[i] = ubatch.pos ? (int32_t) ubatch.pos[i] : 0;
        }
    }
    if (out_contiguous) {
        *out_contiguous = contiguous;
    }
    if (out_start_slot) {
        *out_start_slot = start_slot;
    }
}

bool llama_kv_cache::can_reuse_oasis_graph(const llama_ubatch & ubatch) const {
    if (!oasis_enabled) {
        return true;
    }
    if (!is_oasis_decode_ubatch(ubatch)) {
        // Chunked prefill materializes exact [0..start_pos+n_tokens) scratch whose padded length grows per chunk
        return false;
    }
    if (n_seq_max == 1) {
        return ubatch.n_tokens == 1;
    }
    if (!oasis_graph_valid || !oasis_graph_is_decode || oasis_graph_n_tokens != (int32_t) ubatch.n_tokens) {
        return false;
    }
    bool contiguous = true;
    int32_t start_slot = 0;
    extract_oasis_decode_sig(ubatch, n_seq_max, nullptr, nullptr, &contiguous, &start_slot);
    if (contiguous != oasis_graph_contiguous) {
        return false;
    }
    if (contiguous && start_slot != oasis_graph_start_slot) {
        return false;
    }
    return true;
}

void llama_kv_cache::record_oasis_graph(const llama_ubatch & ubatch, bool is_decode) const {
    if (!oasis_enabled) {
        return;
    }
    oasis_graph_valid     = true;
    oasis_graph_is_decode = is_decode;
    oasis_graph_n_tokens  = (int32_t) ubatch.n_tokens;
    if (is_decode && ubatch.n_tokens > 0) {
        extract_oasis_decode_sig(ubatch, n_seq_max, nullptr, nullptr, &oasis_graph_contiguous, &oasis_graph_start_slot);
    } else {
        oasis_graph_contiguous = true;
        oasis_graph_start_slot = 0;
    }
}

void llama_kv_cache::set_oasis_step(const llama_ubatch * ubatch, bool causal_attn) const {
    if (!oasis_enabled || !ubatch) {
        return;
    }
    oasis_step.start_pos = (ubatch->pos && ubatch->n_tokens > 0) ? (int32_t) ubatch->pos[0] : 0;
    oasis_step.n_tokens  = (int32_t) ubatch->n_tokens;
    oasis_step.causal    = causal_attn;
    if (ubatch->n_tokens > 0 && ubatch->seq_id && ubatch->seq_id[0] && ubatch->n_seq_id && ubatch->n_seq_id[0] > 0) {
        oasis_step.slot_id = (int32_t) ubatch->seq_id[0][0];
    } else {
        oasis_step.slot_id = 0;
    }
    oasis_step.verify_tokens_per_seq = 0;
    if (is_oasis_decode_ubatch(*ubatch)) {
        GGML_ASSERT(ubatch->n_tokens <= GGML_OASISKV_MAX_BATCH_SLOTS);
        oasis_step.n_decode_slots = (int32_t) ubatch->n_tokens;
        extract_oasis_decode_sig(
            *ubatch, n_seq_max,
            oasis_step.decode_slot_ids,
            oasis_step.decode_positions,
            nullptr, nullptr);
        for (int32_t i = 0; i < oasis_step.n_decode_slots; ++i) {
            if (is_oasis_slot_poisoned(oasis_step.decode_slot_ids[i])) {
                throw std::runtime_error(format(
                        "OasisKV set_oasis_step: decode slot %d is poisoned after an earlier backend failure",
                        oasis_step.decode_slot_ids[i]));
            }
        }
    } else if (is_oasis_verify_ubatch(*ubatch)) {
        int32_t b_seq = 0;
        int32_t k_tok = 0;
        const bool ok = extract_oasis_verify_sig(
            *ubatch, n_seq_max,
            oasis_step.decode_slot_ids,
            oasis_step.decode_positions,
            &b_seq, &k_tok);
        GGML_ASSERT(ok);
        oasis_step.n_decode_slots        = b_seq;
        oasis_step.verify_tokens_per_seq = k_tok;
        oasis_step.slot_id               = oasis_step.decode_slot_ids[0];
        oasis_step.start_pos             = oasis_step.decode_positions[0];
        for (int32_t i = 0; i < b_seq; ++i) {
            if (is_oasis_slot_poisoned(oasis_step.decode_slot_ids[i])) {
                throw std::runtime_error(format(
                        "OasisKV set_oasis_step: verify slot %d is poisoned after an earlier backend failure",
                        oasis_step.decode_slot_ids[i]));
            }
        }
    } else {
        if (is_oasis_slot_poisoned(oasis_step.slot_id)) {
            throw std::runtime_error(format(
                    "OasisKV set_oasis_step: prefill slot %d is poisoned after an earlier backend failure",
                    oasis_step.slot_id));
        }
        oasis_step.n_decode_slots = 0;
    }
}

ggml_tensor * llama_kv_cache::get_oasis_hot_k(int32_t il) const {
    return oasis_layers.at(il)->hot_k;
}

ggml_tensor * llama_kv_cache::get_oasis_hot_v(int32_t il) const {
    return oasis_layers.at(il)->hot_v;
}

ggml_tensor * llama_kv_cache::get_oasis_hot_rel_pos(int32_t il) const {
    return oasis_layers.at(il)->hot_rel_pos;
}

void llama_kv_cache::build_oasis_decode_append(
        ggml_context * ctx, int32_t il, const llama_ubatch & ubatch,
        ggml_tensor * q_cur, ggml_tensor * k_cur, ggml_tensor * v_cur,
        ggml_tensor ** out_k, ggml_tensor ** out_v, ggml_tensor ** out_mask, ggml_tensor ** out_rel_pos) const {
    auto * info = oasis_layers.at(il).get();
    auto * dp   = info->dev_pool;

    ggml_tensor * dep0 = k_cur;
    ggml_tensor * dep1 = v_cur;
    if (info->kv_source_il >= 0) {
        GGML_ASSERT(k_cur == nullptr && v_cur == nullptr);
        dep0 = q_cur;
        dep1 = oasis_layers.at(info->kv_source_il)->hot_k;
    }

    const int64_t b_dec = (int64_t) ubatch.n_tokens;
    bool is_contig = true;
    int32_t start_slot = 0;
    extract_oasis_decode_sig(ubatch, n_seq_max, nullptr, nullptr, &is_contig, &start_slot);

    if (n_seq_max == 1) {
        GGML_ASSERT(b_dec == 1 && start_slot == 0);
        ggml_tensor * args[5] = { dep0, dep1, info->hot_k, info->hot_v, info->hot_rel_pos };
        const int n_args = info->hot_rel_pos ? 5 : 4;
        ggml_tensor * res = ggml_custom_inplace(
                ctx, info->hot_mask, args, n_args,
                dp->api->cpu_abort_guard,
                GGML_OASISKV_CUSTOM_MAGIC,
                &info->desc_decode_append);
        ggml_format_name(res, "oasiskv_decode_append_l%d", il);
        *out_k    = info->hot_k;
        *out_v    = info->hot_v;
        *out_mask = res;
        if (out_rel_pos) {
            *out_rel_pos = info->hot_rel_pos;
        }
        return;
    }

    if (is_contig) {
        const size_t k_off   = (size_t) start_slot * info->hot_k->nb[3];
        const size_t v_off   = (size_t) start_slot * info->hot_v->nb[3];
        const size_t m_off   = (size_t) start_slot * info->hot_mask->nb[3];
        ggml_tensor * k_view = ggml_view_4d(
                ctx, info->hot_k,
                info->hot_k->ne[0], info->hot_k->ne[1], info->hot_k->ne[2], b_dec,
                info->hot_k->nb[1], info->hot_k->nb[2], info->hot_k->nb[3], k_off);
        ggml_tensor * v_view = ggml_view_4d(
                ctx, info->hot_v,
                info->hot_v->ne[0], info->hot_v->ne[1], info->hot_v->ne[2], b_dec,
                info->hot_v->nb[1], info->hot_v->nb[2], info->hot_v->nb[3], v_off);
        ggml_tensor * m_view = ggml_view_4d(
                ctx, info->hot_mask,
                info->hot_mask->ne[0], info->hot_mask->ne[1], info->hot_mask->ne[2], b_dec,
                info->hot_mask->nb[1], info->hot_mask->nb[2], info->hot_mask->nb[3], m_off);
        ggml_tensor * r_view = nullptr;
        if (info->hot_rel_pos) {
            const size_t r_off = (size_t) start_slot * info->hot_rel_pos->nb[1];
            r_view = ggml_view_2d(
                    ctx, info->hot_rel_pos,
                    info->hot_rel_pos->ne[0], b_dec,
                    info->hot_rel_pos->nb[1], r_off);
        }

        ggml_tensor * args[5] = { dep0, dep1, k_view, v_view, r_view };
        const int n_args = r_view ? 5 : 4;
        ggml_tensor * res = ggml_custom_inplace(
                ctx, m_view, args, n_args,
                dp->api->cpu_abort_guard,
                GGML_OASISKV_CUSTOM_MAGIC,
                &info->desc_decode_append);
        ggml_format_name(res, "oasiskv_decode_append_l%d", il);
        *out_k    = k_view;
        *out_v    = v_view;
        *out_mask = res;
        if (out_rel_pos) {
            *out_rel_pos = r_view;
        }
        return;
    }

    // Non-contiguous active slots (e.g., {0, 2}): gather active hot slabs/masks into 1-layer shared scratch
    ggml_tensor * gk = ggml_new_tensor_4d(ctx, info->hot_k->type, info->hot_k->ne[0], info->hot_k->ne[1], info->hot_k->ne[2], b_dec);
    ggml_tensor * gv = ggml_new_tensor_4d(ctx, info->hot_v->type, info->hot_v->ne[0], info->hot_v->ne[1], info->hot_v->ne[2], b_dec);
    ggml_tensor * gm = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, info->hot_mask->ne[0], info->hot_mask->ne[1], info->hot_mask->ne[2], b_dec);
    ggml_tensor * gr = info->hot_rel_pos ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, info->hot_rel_pos->ne[0], b_dec) : nullptr;
    ggml_format_name(gk, "oasiskv_gather_k_l%d", il);
    ggml_format_name(gv, "oasiskv_gather_v_l%d", il);
    ggml_format_name(gm, "oasiskv_gather_mask_l%d", il);
    if (gr) {
        ggml_format_name(gr, "oasiskv_gather_rel_pos_l%d", il);
    }

    if (dp->no_alloc) {
        gk->buffer = dp->dummy_buf.get();
        gv->buffer = dp->dummy_buf.get();
        gm->buffer = dp->dummy_buf.get();
        if (gr) {
            gr->buffer = dp->dummy_buf.get();
        }
    } else {
        void * k_ptr = nullptr;
        void * v_ptr = nullptr;
        void * m_ptr = nullptr;
        void * r_ptr = nullptr;
        size_t kv_bytes = 0, mask_bytes = 0, rel_bytes = 0;
        char err_buf[512] = {};
        if (!dp->api->pool_ensure_decode_gather(
                dp->pool, &k_ptr, &v_ptr, &m_ptr, &r_ptr,
                &kv_bytes, &mask_bytes, &rel_bytes,
                err_buf, sizeof(err_buf))) {
            throw std::runtime_error(format("OasisKV pool_ensure_decode_gather(%s) failed: %s",
                    dp->dev_name.c_str(), err_buf));
        }
        if (!dp->gather_k_buf || k_ptr != dp->gather_k_ptr) {
            dp->gather_k_buf.reset(dp->api->wrap_dev_ptr(dp->device_id, k_ptr, kv_bytes));
            dp->gather_v_buf.reset(dp->api->wrap_dev_ptr(dp->device_id, v_ptr, kv_bytes));
            dp->gather_mask_buf.reset(dp->api->wrap_dev_ptr(dp->device_id, m_ptr, mask_bytes));
            if (!dp->gather_k_buf || !dp->gather_v_buf || !dp->gather_mask_buf) {
                throw std::runtime_error("OasisKV: wrap_dev_ptr failed for decode gather scratch");
            }
            if (gr) {
                dp->gather_rel_pos_buf.reset(dp->api->wrap_dev_ptr(dp->device_id, r_ptr, rel_bytes));
                if (!dp->gather_rel_pos_buf) {
                    throw std::runtime_error("OasisKV: wrap_dev_ptr failed for decode gather rel_pos");
                }
            }
            dp->gather_k_ptr       = k_ptr;
            dp->gather_v_ptr       = v_ptr;
            dp->gather_mask_ptr    = m_ptr;
            dp->gather_rel_pos_ptr = r_ptr;
        }
        gk->buffer = dp->gather_k_buf.get();
        gk->data   = dp->gather_k_ptr;
        gv->buffer = dp->gather_v_buf.get();
        gv->data   = dp->gather_v_ptr;
        gm->buffer = dp->gather_mask_buf.get();
        gm->data   = dp->gather_mask_ptr;
        if (gr) {
            gr->buffer = dp->gather_rel_pos_buf.get();
            gr->data   = dp->gather_rel_pos_ptr;
        }
    }

    ggml_tensor * args[5] = { dep0, dep1, gk, gv, gr };
    const int n_args = gr ? 5 : 4;
    ggml_tensor * res = ggml_custom_inplace(
            ctx, gm, args, n_args,
            dp->api->cpu_abort_guard,
            GGML_OASISKV_CUSTOM_MAGIC,
            &info->desc_decode_append_gather);
    ggml_format_name(res, "oasiskv_decode_append_gather_l%d", il);
    *out_k    = gk;
    *out_v    = gv;
    *out_mask = res;
    if (out_rel_pos) {
        *out_rel_pos = gr;
    }
}

ggml_tensor * llama_kv_cache::build_oasis_decode_lookahead(ggml_context * ctx, int32_t il, ggml_tensor * attn_out, ggml_tensor * q_cur) const {
    auto * info = oasis_layers.at(il).get();
    ggml_tensor * args[1] = { q_cur };
    ggml_tensor * res = ggml_custom_inplace(
            ctx, attn_out, args, 1,
            info->dev_pool->api->cpu_abort_guard,
            GGML_OASISKV_CUSTOM_MAGIC,
            &info->desc_decode_lookahead);
    ggml_format_name(res, "oasiskv_decode_lookahead_l%d", il);
    return res;
}

void llama_kv_cache::build_oasis_verify_prepare(
        ggml_context * ctx, int32_t il, const llama_ubatch & ubatch,
        ggml_tensor * q_cur, ggml_tensor * k_cur, ggml_tensor * v_cur,
        ggml_tensor ** out_k, ggml_tensor ** out_v, ggml_tensor ** out_mask, ggml_tensor ** out_rel_pos) const {
    auto * info = oasis_layers.at(il).get();
    auto * dp   = info->dev_pool;

    int32_t b_seq = 0;
    int32_t k_tok = 0;
    const bool ok = extract_oasis_verify_sig(ubatch, n_seq_max, nullptr, nullptr, &b_seq, &k_tok);
    GGML_ASSERT(ok);

    const int64_t n_kv = GGML_PAD((int64_t) oasis_hot_kv_len + (int64_t) k_tok, 256);

    ggml_tensor * vk = ggml_new_tensor_4d(ctx, info->hot_k->type, info->hot_k->ne[0], n_kv, info->hot_k->ne[2], b_seq);
    ggml_tensor * vv = ggml_new_tensor_4d(ctx, info->hot_v->type, info->hot_v->ne[0], n_kv, info->hot_v->ne[2], b_seq);
    ggml_tensor * vm = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, k_tok, info->hot_mask->ne[2], b_seq);
    ggml_tensor * vr = info->hot_rel_pos ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, (int64_t) b_seq * k_tok) : nullptr;
    ggml_format_name(vk, "oasiskv_verify_k_l%d", il);
    ggml_format_name(vv, "oasiskv_verify_v_l%d", il);
    ggml_format_name(vm, "oasiskv_verify_mask_l%d", il);
    if (vr) {
        ggml_format_name(vr, "oasiskv_verify_rel_pos_l%d", il);
    }

    if (dp->no_alloc) {
        vk->buffer = dp->dummy_buf.get();
        vv->buffer = dp->dummy_buf.get();
        vm->buffer = dp->dummy_buf.get();
        if (vr) {
            vr->buffer = dp->dummy_buf.get();
        }
    } else {
        // Release stale ggml wrappers BEFORE pool_ensure_verify_scratch may grow and free old buffers.
        if (b_seq > dp->verify_cap_slots || k_tok > dp->verify_cap_k || n_kv > dp->verify_cap_n_kv) {
            dp->verify_k_buf.reset();
            dp->verify_v_buf.reset();
            dp->verify_mask_buf.reset();
            dp->verify_rel_pos_buf.reset();
            dp->verify_k_ptr       = nullptr;
            dp->verify_v_ptr       = nullptr;
            dp->verify_mask_ptr    = nullptr;
            dp->verify_rel_pos_ptr = nullptr;
            dp->verify_cap_slots   = 0;
            dp->verify_cap_k       = 0;
            dp->verify_cap_n_kv    = 0;
        }
        void *  k_ptr      = nullptr;
        void *  v_ptr      = nullptr;
        void *  m_ptr      = nullptr;
        void *  r_ptr      = nullptr;
        size_t  kv_bytes   = 0;
        size_t  mask_bytes = 0;
        size_t  rel_bytes  = 0;
        int32_t cap_n_kv   = 0;
        char    err_buf[512] = {};
        if (!dp->api->pool_ensure_verify_scratch(
                dp->pool, b_seq, k_tok,
                &k_ptr, &v_ptr, &m_ptr, &r_ptr,
                &kv_bytes, &mask_bytes, &rel_bytes, &cap_n_kv,
                err_buf, sizeof(err_buf))) {
            throw std::runtime_error(format("OasisKV pool_ensure_verify_scratch(%s, slots=%d, K=%d) failed: %s",
                    dp->dev_name.c_str(), b_seq, k_tok, err_buf));
        }
        GGML_ASSERT(cap_n_kv >= n_kv);
        if (!dp->verify_k_buf || k_ptr != dp->verify_k_ptr || v_ptr != dp->verify_v_ptr || m_ptr != dp->verify_mask_ptr) {
            dp->verify_k_buf.reset(dp->api->wrap_dev_ptr(dp->device_id, k_ptr, kv_bytes));
            dp->verify_v_buf.reset(dp->api->wrap_dev_ptr(dp->device_id, v_ptr, kv_bytes));
            dp->verify_mask_buf.reset(dp->api->wrap_dev_ptr(dp->device_id, m_ptr, mask_bytes));
            if (!dp->verify_k_buf || !dp->verify_v_buf || !dp->verify_mask_buf) {
                throw std::runtime_error("OasisKV: wrap_dev_ptr failed for verify scratch");
            }
            if (vr) {
                dp->verify_rel_pos_buf.reset(dp->api->wrap_dev_ptr(dp->device_id, r_ptr, rel_bytes));
                if (!dp->verify_rel_pos_buf) {
                    throw std::runtime_error("OasisKV: wrap_dev_ptr failed for verify rel_pos");
                }
            }
            dp->verify_k_ptr       = k_ptr;
            dp->verify_v_ptr       = v_ptr;
            dp->verify_mask_ptr    = m_ptr;
            dp->verify_rel_pos_ptr = r_ptr;
        }
        dp->verify_cap_slots = std::max(dp->verify_cap_slots, b_seq);
        dp->verify_cap_k     = std::max(dp->verify_cap_k, k_tok);
        dp->verify_cap_n_kv  = std::max(dp->verify_cap_n_kv, cap_n_kv);

        vk->buffer = dp->verify_k_buf.get();
        vk->data   = dp->verify_k_ptr;
        vv->buffer = dp->verify_v_buf.get();
        vv->data   = dp->verify_v_ptr;
        vm->buffer = dp->verify_mask_buf.get();
        vm->data   = dp->verify_mask_ptr;
        if (vr) {
            vr->buffer = dp->verify_rel_pos_buf.get();
            vr->data   = dp->verify_rel_pos_ptr;
        }
    }

    ggml_tensor * dep_k = k_cur;
    ggml_tensor * dep_v = v_cur;
    if (info->kv_source_il >= 0) {
        GGML_ASSERT(k_cur == nullptr && v_cur == nullptr);
        dep_k = q_cur;
        dep_v = oasis_layers.at(info->kv_source_il)->hot_k;
    }
    ggml_tensor * args[5] = { vv, vm, dep_k, dep_v, vr };
    const int n_args = vr ? 5 : 4;
    ggml_tensor * prep_k = ggml_custom_inplace(
            ctx, vk, args, n_args,
            dp->api->cpu_abort_guard,
            GGML_OASISKV_CUSTOM_MAGIC,
            &info->desc_verify_prepare);
    ggml_format_name(prep_k, "oasiskv_verify_prepare_l%d", il);

    *out_k    = prep_k;
    *out_v    = vv;
    *out_mask = vm;
    if (out_rel_pos) {
        *out_rel_pos = vr;
    }
}

ggml_tensor * llama_kv_cache::build_oasis_verify_commit(
        ggml_context * ctx, int32_t il, ggml_tensor * attn_out,
        ggml_tensor * q_cur, ggml_tensor * k_cur, ggml_tensor * v_cur) const {
    auto * info = oasis_layers.at(il).get();
    ggml_tensor * res = nullptr;
    if (info->kv_source_il >= 0) {
        GGML_ASSERT(k_cur == nullptr && v_cur == nullptr);
        ggml_tensor * args[2] = { q_cur, oasis_layers.at(info->kv_source_il)->hot_k };
        res = ggml_custom_inplace(
                ctx, attn_out, args, 2,
                info->dev_pool->api->cpu_abort_guard,
                GGML_OASISKV_CUSTOM_MAGIC,
                &info->desc_verify_commit);
    } else {
        ggml_tensor * args[3] = { q_cur, k_cur, v_cur };
        res = ggml_custom_inplace(
                ctx, attn_out, args, 3,
                info->dev_pool->api->cpu_abort_guard,
                GGML_OASISKV_CUSTOM_MAGIC,
                &info->desc_verify_commit);
    }
    ggml_format_name(res, "oasiskv_verify_commit_l%d", il);
    return res;
}

void llama_kv_cache::build_oasis_prefill_materialize(
        ggml_context * ctx, int32_t il,
        ggml_tensor * q_cur, ggml_tensor * k_cur, ggml_tensor * v_cur, int64_t total_kv_len,
        ggml_tensor ** out_k, ggml_tensor ** out_v) const {
    auto * info = oasis_layers.at(il).get();
    auto * dp   = info->dev_pool;

    ggml_tensor * sk = ggml_new_tensor_4d(ctx, info->hot_k->type, info->hot_k->ne[0], total_kv_len, info->hot_k->ne[2], 1);
    ggml_tensor * sv = ggml_new_tensor_4d(ctx, info->hot_v->type, info->hot_v->ne[0], total_kv_len, info->hot_v->ne[2], 1);
    ggml_format_name(sk, "oasiskv_prefill_scratch_k_l%d", il);
    ggml_format_name(sv, "oasiskv_prefill_scratch_v_l%d", il);

    if (dp->no_alloc) {
        sk->buffer = dp->dummy_buf.get();
        sv->buffer = dp->dummy_buf.get();
    } else {
        void *  k_ptr      = nullptr;
        void *  v_ptr      = nullptr;
        size_t  buf_bytes  = 0;
        int32_t cap_tokens = 0;
        char    err_buf[512] = {};
        if (!dp->api->pool_ensure_prefill_scratch(
                dp->pool, (int32_t) total_kv_len,
                &k_ptr, &v_ptr, &buf_bytes, &cap_tokens,
                err_buf, sizeof(err_buf))) {
            throw std::runtime_error(format("OasisKV pool_ensure_prefill_scratch(%s, %lld) failed: %s",
                    dp->dev_name.c_str(), (long long) total_kv_len, err_buf));
        }

        if (!dp->scratch_k_buf || !dp->scratch_v_buf ||
            k_ptr != dp->scratch_k_ptr || v_ptr != dp->scratch_v_ptr || cap_tokens != dp->scratch_cap_tokens) {
            dp->scratch_k_buf.reset(dp->api->wrap_dev_ptr(dp->device_id, k_ptr, buf_bytes));
            dp->scratch_v_buf.reset(dp->api->wrap_dev_ptr(dp->device_id, v_ptr, buf_bytes));
            if (!dp->scratch_k_buf || !dp->scratch_v_buf) {
                throw std::runtime_error("OasisKV: wrap_dev_ptr failed for prefill scratch");
            }
            dp->scratch_k_ptr      = k_ptr;
            dp->scratch_v_ptr      = v_ptr;
            dp->scratch_cap_tokens = cap_tokens;
        }

        sk->buffer = dp->scratch_k_buf.get();
        sk->data   = dp->scratch_k_ptr;
        sv->buffer = dp->scratch_v_buf.get();
        sv->data   = dp->scratch_v_ptr;
    }

    ggml_tensor * dep1 = k_cur;
    ggml_tensor * dep2 = v_cur;
    if (info->kv_source_il >= 0) {
        GGML_ASSERT(k_cur == nullptr && v_cur == nullptr);
        dep1 = q_cur;
        dep2 = oasis_layers.at(info->kv_source_il)->hot_k;
    }
    ggml_tensor * args[3] = { sv, dep1, dep2 };
    ggml_tensor * mat_k = ggml_custom_inplace(
            ctx, sk, args, 3,
            dp->api->cpu_abort_guard,
            GGML_OASISKV_CUSTOM_MAGIC,
            &info->desc_prefill_materialize);
    ggml_format_name(mat_k, "oasiskv_prefill_mat_l%d", il);

    *out_k = mat_k;
    *out_v = sv;
}

ggml_tensor * llama_kv_cache::build_oasis_prefill_mask(ggml_context * ctx, int32_t il, ggml_tensor * k_mat, int64_t n_tokens, int64_t total_kv_len) const {
    auto * info = oasis_layers.at(il).get();
    ggml_tensor * args[1] = { k_mat };
    // Shared causal mask across all heads (ne[2] = 1): 16x-32x smaller & enables use_gqa_opt MMA FlashAttention
    ggml_tensor * res = ggml_custom_4d(
            ctx, GGML_TYPE_F16,
            total_kv_len, n_tokens, 1, 1,
            args, 1,
            info->dev_pool->api->cpu_abort_guard,
            GGML_OASISKV_CUSTOM_MAGIC,
            &info->desc_prefill_mask);
    ggml_format_name(res, "oasiskv_prefill_mask_l%d", il);
    return res;
}

ggml_tensor * llama_kv_cache::build_oasis_prefill_rel_pos(ggml_context * ctx, int32_t il, ggml_tensor * k_mat, int64_t n_tokens, int64_t total_kv_len) const {
    auto * info = oasis_layers.at(il).get();
    ggml_tensor * args[1] = { k_mat };
    ggml_tensor * res = ggml_custom_4d(
            ctx, GGML_TYPE_I32,
            total_kv_len, n_tokens, 1, 1,
            args, 1,
            info->dev_pool->api->cpu_abort_guard,
            GGML_OASISKV_CUSTOM_MAGIC,
            &info->desc_prefill_rel_pos);
    ggml_format_name(res, "oasiskv_prefill_rel_pos_l%d", il);
    return res;
}

ggml_tensor * llama_kv_cache::build_oasis_prefill_commit(ggml_context * ctx, int32_t il, ggml_tensor * attn_out, ggml_tensor * q_cur, ggml_tensor * k_cur, ggml_tensor * v_cur) const {
    auto * info = oasis_layers.at(il).get();
    ggml_tensor * res = nullptr;
    if (info->kv_source_il >= 0) {
        GGML_ASSERT(k_cur == nullptr && v_cur == nullptr);
        ggml_tensor * args[2] = { q_cur, oasis_layers.at(info->kv_source_il)->hot_k };
        res = ggml_custom_inplace(
                ctx, attn_out, args, 2,
                info->dev_pool->api->cpu_abort_guard,
                GGML_OASISKV_CUSTOM_MAGIC,
                &info->desc_prefill_commit);
    } else {
        ggml_tensor * args[3] = { q_cur, k_cur, v_cur };
        res = ggml_custom_inplace(
                ctx, attn_out, args, 3,
                info->dev_pool->api->cpu_abort_guard,
                GGML_OASISKV_CUSTOM_MAGIC,
                &info->desc_prefill_commit);
    }
    ggml_format_name(res, "oasiskv_prefill_commit_l%d", il);
    return res;
}

ggml_tensor * llama_kv_cache::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);

    ggml_set_input(k_idxs);
    ggml_set_name(k_idxs, "attn_inp_k_idxs");

    return k_idxs;
}

ggml_tensor * llama_kv_cache::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * v_idxs;

    if (!v_trans) {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    } else {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens*hparams.n_embd_v_gqa_max());
    }

    ggml_set_input(v_idxs);
    ggml_set_name(v_idxs, "attn_inp_v_idxs");

    return v_idxs;
}

std::vector<ggml_tensor *> llama_kv_cache::get_k_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].k_rot;
    }
    return res;
}

std::vector<ggml_tensor *> llama_kv_cache::get_v_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].v_rot;
    }
    return res;
}

void llama_kv_cache::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const int64_t offs = sinfo.strm[s]*get_size();

        for (uint32_t i = 0; i < sinfo.size(); ++i) {
            data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
        }
    }
}

void llama_kv_cache::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    if (!v_trans) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*get_size();

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
            }
        }
    } else {
        // note: the V cache is transposed when not using flash attention
        const int64_t kv_size = get_size();

        const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa_max();

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*kv_size*n_embd_v_gqa;

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    data[s*sinfo.size()*n_embd_v_gqa + i*n_embd_v_gqa + j] = offs + j*kv_size + sinfo.idxs[s][i];
                }
            }
        }
    }
}

void llama_kv_cache::set_input_k_shift(ggml_tensor * dst) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int32_t * data = (int32_t *) dst->data;

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];

        for (uint32_t i = 0; i < cells.size(); ++i) {
            data[s*cells.size() + i] = cells.is_empty(i) ? 0 : cells.get_shift(i);
        }
    }
}

struct args_set_input_attn_mask {
    const llama_hparams & hparams;
    const llama_ubatch  * ubatch;

    const std::vector<llama_kv_cells> & v_cells;
    const std::vector<uint32_t>       & seq_to_stream;

    uint32_t       n_swa;
    llama_swa_type swa_type;

    int64_t n_kv;
    int64_t n_stream;
    int64_t n_tps;

    // cell of each mask column per stream, nullptr if the columns are the cells
    const int32_t * rows;

    // every token of a sequence reuses the mask row of the first one (dspark draft blocks)
    bool block_uniform;
};

template<typename T, bool causal, bool swa, bool is_2d, bool alibi>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
  //const auto & hparams = args.hparams;
    const auto & ubatch  = args.ubatch;

    const auto & v_cells       = args.v_cells;
    const auto & seq_to_stream = args.seq_to_stream;

    const uint32_t       n_swa    = args.n_swa;
    const llama_swa_type swa_type = args.swa_type;

    const int64_t n_kv     = args.n_kv;
    const int64_t n_stream = args.n_stream;
    const int64_t n_tps    = args.n_tps;

    const int32_t * rows_all = args.rows;

    const T mask_keep = llama_cast<T>(0.0f);
    const T mask_drop = llama_cast<T>(-INFINITY);

    // the min position in the batch for each sequence
    llama_pos seq_pos_min[LLAMA_MAX_SEQ];
    std::fill(seq_pos_min, seq_pos_min + LLAMA_MAX_SEQ, INT32_MAX);

    // first token of each sequence, used when the mask rows are shared within a sequence
    uint32_t seq_first[LLAMA_MAX_SEQ];
    std::fill(seq_first, seq_first + LLAMA_MAX_SEQ, ubatch->n_tokens);

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];

        seq_pos_min[seq_id] = std::min(seq_pos_min[seq_id], ubatch->pos[i]);
        seq_first[seq_id]   = std::min(seq_first[seq_id],   i);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        // bookkeeping of the KQ mask cells that could change for other tokens of the same sequence
        std::unordered_map<llama_seq_id, uint32_t>              seq_srct;
        std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idxs;

        const int32_t * rows = rows_all ? rows_all + s*n_kv : nullptr;

        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];

            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

            // shared mask rows: every query of the sequence uses the row of its first token
            const uint32_t iq = args.block_uniform ? seq_first[seq_id] : i;

                  llama_pos p0 = -1;
            const llama_pos p1 = ubatch->pos[iq];

            // for M-RoPE
            const llama_pos p1_x = is_2d ? ubatch->pos[iq + ubatch->n_tokens*2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[iq + ubatch->n_tokens]   : 0;

            const uint64_t idst = n_kv*i;

            // for tokens of the same sequence, the mask is mostly the same, so we can reuse it
            // the only cells that could change are the ones that are with similar positions as the
            //   ones in the batch (i.e. due to causal masking, SWA, etc.)
            // keep track of those cells and shortcut the loop to save time
            // note: this optimization is not compatible with Alibi position encoding
            // ref:  https://github.com/ggml-org/llama.cpp/pull/18842
            bool prev = false;

            auto & idxs = seq_idxs[seq_id];

            if (!alibi) {
                if (seq_srct.find(seq_id) != seq_srct.end()) {
                    const uint32_t srct = seq_srct[seq_id];

                    const uint64_t idst_prev = n_kv*srct;

                    std::copy(data + idst_prev, data + idst_prev + n_kv, data + idst);

                    prev = true;
                } else {
                    idxs.clear();
                    idxs.reserve(ubatch->n_tokens + n_swa + 32);

                    seq_srct[seq_id] = i;
                }
            }

            for (uint32_t jj = 0; jj < n_kv; ++jj) {
                // column of the mask
                uint32_t c = jj;

                // we have an exiting mask for this sequence -> update just seq_idxs
                if (!alibi) {
                    if (prev) {
                        if (jj >= idxs.size()) {
                            break;
                        }

                        c = idxs[jj];
                    }
                }

                // cell of the column, negative for padding
                const int32_t j = rows ? rows[c] : (int32_t) c;

                if (j < 0 || cells.is_empty(j)) {
                    goto skip;
                }

                // mask the token if not the same sequence
                if (!cells.seq_has(j, seq_id)) {
                    goto skip;
                }

                p0 = cells.pos_get(j);

                if (!alibi) {
                    if (!prev) {
                        // record all cells for which: p0 >= seq_pos_min[seq_id] - n_swa - 32
                        if (p0 + (int32_t) (n_swa + 32) >= seq_pos_min[seq_id]) {
                            idxs.push_back(c);
                        }
                    }
                }

                if (causal) {
                    // mask future tokens
                    if (p0 > p1) {
                        goto skip;
                    }

                    // M-RoPE causal mask
                    if (is_2d) {
                        if (p0 == p1) {
                            const auto & p0_ext = cells.ext_get(j);

                            if (p0_ext.is_2d_gt(p1_x, p1_y)) {
                                goto skip;
                            }
                        }
                    }
                }

                // apply SWA if any
                if (swa) {
                    // see llama_non_causal_type
                    const bool in_span = !causal && args.hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_FULL && p0 >= seq_pos_min[seq_id];
                    if (!in_span && llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                        goto skip;
                    }
                }

                if (alibi) {
                    data[idst + c] = llama_cast<T>(static_cast<float>(-std::abs(p0 - p1)));
                } else {
                    data[idst + c] = mask_keep;
                }

                continue;
skip:
                data[idst + c] = mask_drop;
            }
        }
    }
}

template<typename T, bool causal, bool swa, bool is_2d>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool alibi = args.hparams.use_alibi;
    if (alibi) {
        set_input_attn_mask_impl<T, causal, swa, is_2d, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, is_2d, false>(args, data);
    }
}

template<typename T, bool causal, bool swa>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool is_2d = args.ubatch->is_pos_2d();
    if (is_2d) {
        set_input_attn_mask_impl<T, causal, swa, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, false>(args, data);
    }
}

template<typename T, bool causal>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool swa = args.swa_type != LLAMA_SWA_TYPE_NONE;
    if (swa) {
        set_input_attn_mask_impl<T, causal, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, false>(args, data);
    }
}

template<typename T>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data, bool causal_attn) {
    if (causal_attn) {
        set_input_attn_mask_impl<T, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, false>(args, data);
    }
}

void llama_kv_cache::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    // fill the cell rows of each slice
    if (attn_mask.rows && attn_mask.rows->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(attn_mask.rows->buffer));
        GGML_ASSERT(n_stream == 1);

        const int64_t n_rows   = attn_mask.rows->ne[0];
        const int64_t n_slices = attn_mask.rows->ne[1];

        const auto & cells = v_cells[0];
        int32_t * data = (int32_t *) attn_mask.rows->data;

        cells.get_seq_cells(get_kv_rows_slices(*ubatch, n_slices, n_swa, swa_type), data, n_rows);
    }

    // the mask is left unallocated when the graph only stores K/V without attending
    if (attn_mask.raw && attn_mask.raw->buffer) {
        ggml_tensor * dst = attn_mask.raw;
        const int32_t * rows = attn_mask.rows && attn_mask.rows->buffer ? (const int32_t *) attn_mask.rows->data : nullptr;

        const uint32_t n_tokens = ubatch->n_tokens;

        const int64_t n_kv     = dst->ne[0];
        const int64_t n_stream = dst->ne[3]; // num streams in the current ubatch

        GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

        if (rows) {
            GGML_ASSERT(attn_mask.rows->ne[0] == n_kv && attn_mask.rows->ne[1] == n_stream);
        }

        GGML_ASSERT(n_tokens%n_stream == 0);

        // n_tps == n_tokens_per_stream
        const int64_t n_tps = n_tokens/n_stream;

        // see llama_non_causal_type
        // only the SWA cache (or the SWA layers of a single cache) become non-causal
        if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_ONLY) {
            causal_attn = swa_type == LLAMA_SWA_TYPE_NONE;
        }
        if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY) {
            causal_attn = swa_type != LLAMA_SWA_TYPE_NONE;
        }

        //const int64_t t_start = ggml_time_us();

        const args_set_input_attn_mask args = {
            /*.hparams          =*/ hparams,
            /*.ubatch           =*/ ubatch,
            /*.v_cells          =*/ v_cells,
            /*.seq_to_stream    =*/ seq_to_stream,
            /*.n_swa            =*/ n_swa,
            /*.swa_type         =*/ swa_type,
            /*.n_kv             =*/ n_kv,
            /*.n_stream         =*/ n_stream,
            /*.n_tps            =*/ n_tps,
            /*.rows             =*/ rows,
            /*.block_uniform    =*/ attn_mask.block_uniform,
        };

        if (dst->type == GGML_TYPE_F16) {
            set_input_attn_mask_impl<ggml_fp16_t>(args, (ggml_fp16_t *) dst->data, causal_attn);
        } else {
            set_input_attn_mask_impl<float>(args, (float *) dst->data, causal_attn);
        }

        //const int64_t t_end = ggml_time_us();

        //LLAMA_LOG_ERROR("%s: kq mask time: %0.3f ms\n", __func__, (t_end - t_start)/1000.0);
    }
}

void llama_kv_cache::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    const auto & cells = v_cells[0];

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    int32_t * data = (int32_t *) dst->data;

    const int32_t n_kv = dst->ne[0];

    for (int h = 0; h < 1; ++h) {
        for (int i = 0; i < n_tokens; ++i) {
            for (int j = 0; j < n_kv; ++j) {
                // the position when the cells is empty is irrelevant - it will be masked out later in the attention
                const llama_pos p0 = cells.is_empty(j) ? -1 : cells.pos_get(j);

                data[h*(n_kv*n_tokens) + i*n_kv + j] = llama_relative_position_bucket(p0, ubatch->pos[i], hparams.n_rel_attn_bkts, false);
            }
        }
    }
}

void llama_kv_cache::set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const {
    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    GGML_ASSERT(pool_idxs->ne[0] == kpool && tail_idxs->ne[0] == kpool);
    GGML_ASSERT(pool_mask->type == GGML_TYPE_F16);
    GGML_ASSERT(sinfo.idxs.size() == 1 && sinfo.idxs[0].size() == ubatch->n_tokens);

    const auto & cells = v_cells[0];

    const int64_t  n_tokens = ubatch->n_tokens;
    const int64_t  n_pool   = pool_idxs->ne[1];
    const uint32_t n_planes = hparams.n_pos_per_embd();
    GGML_ASSERT(pool_mask->ne[0] == n_pool && pool_pos->ne[0] == n_pool*n_planes && n_kv <= cells.size());

    // one pool per kpool consecutive tokens of each sequence of the ubatch, in sequence order
    // the order is the position, then the cell: the tokens of an image share their position with M-RoPE
    // sequences that share a prefix share its pools, a lone sequence has nothing to share
    std::vector<int32_t> idxs;
    std::vector<int32_t> first;
    std::map<std::vector<int32_t>, int32_t> pool_of;
    const bool dedup = ubatch->n_seqs_unq > 1;

    // the pool of each group of each sequence
    std::vector<std::vector<int32_t>> seq_pools(ubatch->n_seqs_unq);

    // the cells of each sequence in order, and the rank of each cell in its sequence
    std::vector<std::vector<int32_t>> order(ubatch->n_seqs_unq);
    std::vector<std::vector<int32_t>> rank (ubatch->n_seqs_unq);

    std::vector<std::pair<llama_pos, int32_t>> seq_cells;
    std::vector<int32_t> members(kpool);
    for (uint32_t s = 0; s < ubatch->n_seqs_unq; ++s) {
        const llama_seq_id seq_id = ubatch->seq_id_unq[s];

        seq_cells.clear();
        for (uint32_t j = 0; j < n_kv; ++j) {
            if (!cells.is_empty(j) && cells.seq_has(j, seq_id)) {
                seq_cells.emplace_back(cells.pos_get(j), (int32_t) j);
            }
        }
        if (!std::is_sorted(seq_cells.begin(), seq_cells.end())) {
            std::sort(seq_cells.begin(), seq_cells.end());
        }

        auto & ord = order[s];
        auto & rnk = rank[s];
        ord.resize(seq_cells.size());
        rnk.assign(n_kv, -1);
        for (size_t r = 0; r < seq_cells.size(); ++r) {
            ord[r] = seq_cells[r].second;
            rnk[ord[r]] = (int32_t) r;
        }

        for (int32_t g = 0; (size_t) (g + 1)*kpool <= ord.size(); ++g) {
            const auto beg = ord.begin() + g*kpool;
            const auto end = beg + kpool;
            int32_t k = (int32_t) first.size();
            if (dedup) {
                members.assign(beg, end);
                k = pool_of.try_emplace(members, k).first->second;
            }
            if (k == (int32_t) first.size()) {
                idxs.insert(idxs.end(), beg, end);
                first.push_back(*beg);
            }
            seq_pools[s].push_back(k);
        }
    }

    if ((int64_t) first.size() > n_pool) {
        GGML_ABORT("the ubatch has %zu pools, the graph has room for %lld", first.size(), (long long) n_pool);
    }

    // an unused pool is never picked, its score is -inf, but its members are still gathered: any cell does
    std::vector<int32_t> pool_idxs_data(kpool*n_pool, 0);
    std::copy(idxs.begin(), idxs.end(), pool_idxs_data.begin());

    // the pooled key is rotated at the position of its first member, the M-RoPE planes are t, y, x, t
    std::vector<int32_t> pool_pos_data(n_pool*n_planes, 0);
    for (size_t k = 0; k < first.size(); ++k) {
        const llama_pos t = cells.pos_get(first[k]);
        pool_pos_data[k] = t;
        if (n_planes == 4) {
            const auto & e = cells.ext_get(first[k]);
            pool_pos_data[1*n_pool + k] = e.y;
            pool_pos_data[2*n_pool + k] = e.x;
            pool_pos_data[3*n_pool + k] = t;
        }
    }

    std::vector<ggml_fp16_t> pool_mask_data(n_pool*n_tokens, ggml_fp32_to_fp16(-INFINITY));
    std::vector<int32_t>     tail_idxs_data(kpool*n_tokens, 0);

    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    for (int64_t i = 0; i < n_tokens; ++i) {
        // a token shared by several sequences has the same history in each, so its first one stands for all
        const llama_seq_id seq_id = ubatch->seq_id[i][0];
        const uint32_t     s      = ubatch->seq_idx[seq_id];
        const int32_t      r      = rank[s][sinfo.idxs[0][i]];
        GGML_ASSERT(r >= 0);
        const int32_t      group  = r/kpool;

        // the token sees the full pools of its sequence before its own
        for (int32_t g = 0; g < group; ++g) {
            pool_mask_data[i*n_pool + seq_pools[s][g]] = zero;
        }

        // the token's own pool, up to the token itself, the token's cell again for the members it does not have yet
        for (int32_t m = 0; m < (int32_t) kpool; ++m) {
            const int32_t rm = group*(int32_t) kpool + m;
            tail_idxs_data[i*kpool + m] = rm <= r ? order[s][rm] : (int32_t) sinfo.idxs[0][i];
        }
    }

    ggml_backend_tensor_set(pool_idxs, pool_idxs_data.data(), 0, ggml_nbytes(pool_idxs));
    ggml_backend_tensor_set(pool_pos,  pool_pos_data.data(),  0, ggml_nbytes(pool_pos));
    ggml_backend_tensor_set(pool_mask, pool_mask_data.data(), 0, ggml_nbytes(pool_mask));
    ggml_backend_tensor_set(tail_idxs, tail_idxs_data.data(), 0, ggml_nbytes(tail_idxs));
}

bool llama_kv_cache::has_cell_ext() const {
    // M-RoPE needs the 2D position, the PLE / Engram n-gram hashes need the token id
    return hparams.n_pos_per_embd() > 1 || hparams.ple_n_heads > 0;
}

void llama_kv_cache::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    const int64_t n_kv = dst->ne[0];
    std::vector<int32_t> data(n_kv * ubatch->n_tokens);
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const auto & cells = v_cells.at(seq_to_stream.at(ubatch->seq_id[i][0]));
        for (int64_t j = 0; j < n_kv; ++j) {
            const int64_t distance = cells.is_empty(j) ? -1 : int64_t(ubatch->pos[i]) - cells.pos_get(j);
            data[i*n_kv + j] = distance >= 0 && distance < extent ? distance : extent;
        }
    }
    ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
}

void llama_kv_cache::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    res.clear();
    res.resize(n_tokens*n, LLAMA_TOKEN_NULL);

    if (n == 0) {
        return;
    }

    // note: apply_ubatch() has already stored the current ubatch, so the cells cover the tokens
    //       of this very ubatch as well, which is what we want
    // the nearest cell at or before a position also resolves M-RoPE gaps, where multiple tokens
    // share the same temporal pos

    // an embd (multimodal) ubatch can repeat one position for a whole image, so positions
    // do not encode the token order; resolve its predecessors by ubatch order instead
    // same for a mixed ubatch
    const bool by_order = !ubatch.token || ubatch.is_mixed();

    std::vector<uint32_t> ord; // index among the ubatch tokens of the same seq
    std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idx;

    if (by_order) {
        ord.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            auto & v = seq_idx[ubatch.seq_id[i][0]];
            ord[i] = v.size();
            v.push_back(i);
        }
    }

    for (uint32_t i = 0; i < n_tokens; ++i) {
        // TODO: a token that belongs to more than one sequence has an ambiguous history.
        //       the n-gram architectures have to reject such batches
        const llama_seq_id seq_id = ubatch.seq_id[i][0];

        for (uint32_t j = 0; j < n; ++j) {
            const llama_pos d = (llama_pos) (n - j);

            llama_pos p;
            if (by_order) {
                const auto & v = seq_idx[seq_id];
                const int64_t k = (int64_t) ord[i] - d;
                // k >= 0: an earlier token of this very ubatch; k < 0: before the chunk
                p = k >= 0 ? ubatch.pos[v[k]] : ubatch.pos[v[0]] + (llama_pos) k;
            } else {
                p = ubatch.pos[i] - d;
            }

            if (p < 0) {
                continue;
            }

            res[i*n + j] = v_cells[seq_to_stream[seq_id]].seq_pos_tok_le(seq_id, p);
        }
    }
}

void llama_kv_cache::get_cells_in_pos_range(
        llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t n_kv, std::vector<uint32_t> & res) const {
    res.clear();
    if (p0 >= p1) {
        return;
    }

    const auto & cells = v_cells.at(seq_to_stream[seq_id]);
    const uint32_t lim = std::min<uint32_t>(n_kv, cells.size());

    for (uint32_t c = 0; c < lim; ++c) {
        if (cells.is_empty(c) || !cells.seq_has(c, seq_id)) {
            continue;
        }
        const llama_pos p = cells.pos_get(c);
        if (p >= p0 && p < p1) {
            res.push_back(c);
        }
    }
}

size_t llama_kv_cache::total_size() const {
    size_t size = 0;

    for (const auto & [_, buf] : ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    return size;
}

size_t llama_kv_cache::size_k_bytes() const {
    size_t size_k_bytes = 0;

    for (const auto & layer : layers) {
        size_k_bytes += layer.k ? ggml_nbytes(layer.k) : 0;
    }

    return size_k_bytes;
}

size_t llama_kv_cache::size_v_bytes() const {
    size_t size_v_bytes = 0;

    for (const auto & layer : layers) {
        size_v_bytes += layer.v ? ggml_nbytes(layer.v) : 0;
    }

    return size_v_bytes;
}

ggml_tensor * llama_kv_cache::build_rope_shift(
        const llama_cparams & cparams,
               ggml_context * ctx,
                ggml_tensor * k,
                ggml_tensor * shift,
                ggml_tensor * rot,
                   uint32_t   il) const {
    const llama_rope_params rp = is_indexer ? model.get_rope_params_indexer(cparams, il) : model.get_rope_params(cparams, il);

    const auto rope_type = rp.type == LLAMA_ROPE_TYPE_MROPE || rp.type == LLAMA_ROPE_TYPE_IMROPE
                                // @ngxson : this is a workaround
                                // for M-RoPE, we want to rotate the whole vector when doing KV shift
                                // a normal RoPE should work, we just need to use the correct ordering
                                // ref: https://github.com/ggml-org/llama.cpp/pull/13870
                                ? LLAMA_ROPE_TYPE_NEOX
                                : rp.type;

    const int64_t n_head_kv     = hparams.n_head_kv(il);
    const int64_t n_embd_k_gqa  = hparams.n_embd_k_gqa(il);
    const int64_t n_embd_head_k = hparams.n_embd_head_k(il);
    const int64_t n_cells       = ggml_nelements(k)/n_embd_k_gqa;

    if (!ggml_is_quantized(k->type) && !ggml_needs_scale(k->type) && !rot && !rp.k_norm) {
        // we rotate only the n_rot dimensions
        ggml_tensor * k_rope =
            ggml_view_3d(ctx, k,
                rp.n_rot, n_head_kv, n_cells,
                ggml_row_size(k->type, n_embd_head_k),
                ggml_row_size(k->type, n_embd_k_gqa),
                ggml_row_size(k->type, rp.n_offs));

        return ggml_rope_ext_inplace(ctx, k_rope,
                shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }

    // convert to f32 -> RoPE -> convert back, on whole rows as a head is not always a multiple of the block size
    ggml_tensor * tmp = ggml_reshape_3d(ctx, ggml_cast(ctx, k, GGML_TYPE_F32), n_embd_head_k, n_head_kv, n_cells);

    // rotate back
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    // the RMS norm commutes with RoPE, but the weight does not
    if (rp.k_norm) {
        tmp = ggml_div(ctx, tmp, rp.k_norm);
    }

    tmp = ggml_rope_ext(ctx, tmp,
            shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
            rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    if (rp.n_offs > 0) {
        tmp = ggml_rope_set_offset(tmp, rp.n_offs);
    }

    if (rp.k_norm) {
        tmp = ggml_mul(ctx, tmp, rp.k_norm);
    }

    // rotate fwd
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    return ggml_cpy(ctx, tmp, k);
}

class llm_graph_input_k_shift : public llm_graph_input_i {
public:
    llm_graph_input_k_shift(const llama_kv_cache * kv_self) : kv_self(kv_self) {}
    virtual ~llm_graph_input_k_shift() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * k_shift; // I32 [kv_size*n_stream]

    const llama_kv_cache * kv_self;
};

void llm_graph_input_k_shift::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (k_shift && k_shift->buffer) {
        kv_self->set_input_k_shift(k_shift);
    }
}

ggml_cgraph * llama_kv_cache::build_graph_shift(llm_graph_result * res, llama_context * lctx) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    GGML_ASSERT(!other);

    auto * ctx = res->get_ctx();
    auto * gf  = res->get_gf();

    auto inp = std::make_unique<llm_graph_input_k_shift>(this);

    inp->k_shift = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) get_size()*n_stream);
    ggml_set_input(inp->k_shift);

    const auto & cparams = lctx->get_cparams();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        if (!hparams.has_rope(il)) {
            continue;
        }

        ggml_tensor * cur = build_rope_shift(cparams, ctx, layer.k, inp->k_shift, layer.k_rot, il);

        ggml_build_forward_expand(gf, cur);
    }

    res->add_input(std::move(inp));

    return gf;
}

void llama_kv_cache::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    if (oasis_enabled && (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE)) {
        LLAMA_LOG_ERROR("%s: OasisKV (--oasiskv) does not support on-device KV state snapshots\n", __func__);
        throw std::runtime_error("OasisKV (--oasiskv) does not support on-device KV state snapshots");
    }

    io.write(&n_stream, sizeof(n_stream));

    if (io.layout_only()) {
        io.write(&n_swa, sizeof(n_swa));
        io.write(&swa_type, sizeof(swa_type));
        state_write_data(io, { 0, {} });
        return;
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        cell_ranges_t cr { s, {} };

        uint32_t cell_count = 0;

        const auto & cells = v_cells[s];

        // Count the number of cells with the specified seq_id
        // Find all the ranges of cells with this seq id (or all, when -1)
        uint32_t cell_range_begin = cells.size();

        for (uint32_t i = 0; i < cells.size(); ++i) {
            bool add_cell = true;

            add_cell = add_cell && !cells.is_empty(i);
            add_cell = add_cell && (seq_id == -1 || cells.seq_has(i, seq_id));

            // check the cell is not SWA-masked
            if (add_cell && seq_id != -1) {
                const bool is_masked = llama_hparams::is_masked_swa(n_swa, swa_type, cells.pos_get(i), cells.seq_pos_max(seq_id));

                add_cell = !is_masked;
            }

            if (add_cell) {
                ++cell_count;
                if (cell_range_begin == cells.size()) {
                    cell_range_begin = i;
                }
            } else {
                if (cell_range_begin != cells.size()) {
                    cr.data.emplace_back(cell_range_begin, i);
                    cell_range_begin = cells.size();
                }
            }
        }

        if (cell_range_begin != cells.size()) {
            cr.data.emplace_back(cell_range_begin, cells.size());
        }

        // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
        uint32_t cell_count_check = 0;
        for (const auto & range : cr.data) {
            cell_count_check += range.second - range.first;
        }
        GGML_ASSERT(cell_count == cell_count_check);

        io.write(&cell_count, sizeof(cell_count));

        // skip empty streams
        if (cell_count == 0) {
            continue;
        }

        state_write_meta(io, cr, seq_id);
        state_write_data(io, cr, seq_id);
    }
}

void llama_kv_cache::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    state_read_sinfo(io, seq_id, flags, nullptr, nullptr);
}

void llama_kv_cache::state_read_sinfo(
        llama_io_read_i & io,
           llama_seq_id   seq_id,
  llama_state_seq_flags   flags,
      slot_info_vec_t *   sinfos_out,
const slot_info_vec_t *   sinfos_in) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    if (oasis_enabled && (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE)) {
        LLAMA_LOG_ERROR("%s: OasisKV (--oasiskv) does not support on-device KV state snapshots\n", __func__);
        throw std::runtime_error("OasisKV (--oasiskv) does not support on-device KV state snapshots");
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (sinfos_out) {
        sinfos_out->assign(n_stream, slot_info{});
    }

    if (sinfos_in && sinfos_in->size() != n_stream) {
        throw std::runtime_error("failed to restore kv cache: mirrored slot layout has the wrong stream count");
    }

    bool restored_any_stream = false;
    try {
        uint32_t n_stream_cur;
        io.read(&n_stream_cur, sizeof(n_stream_cur));
        if (n_stream_cur != n_stream) {
            throw std::runtime_error("n_stream mismatch");
        }

        // a whole-context restore replaces every stream, so the cache is emptied once here
        // clear() resets all streams at once, so doing it per stream below would keep only the last one
        if (seq_id == -1) {
            clear(true);
            if (oasis_enabled && std::any_of(oasis_slot_poisoned.begin(), oasis_slot_poisoned.end(), [](uint8_t p) { return p != 0; })) {
                throw std::runtime_error("OasisKV failed to reset pools before whole-context restore");
            }
        }

        for (uint32_t s = 0; s < n_stream; ++s) {
            uint32_t cell_count;
            io.read(&cell_count, sizeof(cell_count));

            if (cell_count == 0) {
                // a mirrored cache must be empty here as well, or the two no longer agree cell for cell
                if (sinfos_in && !(*sinfos_in)[s].empty()) {
                    throw std::runtime_error("failed to restore kv cache: mirrored cache holds cells this one does not");
                }
                continue;
            }

            const uint32_t strm = seq_id == -1 ? s : seq_to_stream[seq_id];

            slot_info sinfo;

            bool res = true;
            res = res && state_read_meta(io, strm, cell_count, sinfo, seq_id, sinfos_in ? &(*sinfos_in)[s] : nullptr);

            try {
                res = res && state_read_data(io, strm, cell_count, sinfo, seq_id);
            } catch (...) {
                res = false;
            }

            if (!res) {
                state_clear(seq_id, strm, sinfo);
                throw std::runtime_error("failed to restore kv cache");
            }

            restored_any_stream = true;

            if (sinfos_out) {
                (*sinfos_out)[s] = sinfo;
            }
        }
    } catch (...) {
        // Ensure truncated header/metadata reads never leave partial or stale state behind.
        state_clear(seq_id);
        throw;
    }

    if (seq_id != -1 && !restored_any_stream) {
        if (!seq_rm(seq_id, -1, -1) || (oasis_enabled && !oasis_reset_slot((int32_t) seq_id))) {
            state_clear(seq_id);
            throw std::runtime_error(format("failed to reset destination slot %d while restoring empty kv snapshot", seq_id));
        }
    }
}

void llama_kv_cache::state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id) const {
    const auto & cells = v_cells[cr.strm];

    for (const auto & range : cr.data) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            std::vector<llama_seq_id> seq_ids;

            for (llama_seq_id cur = 0; cur < (int) n_seq_max; ++cur) {
                if (cur == seq_id || seq_id == -1) {
                    if (cells.seq_has(i, cur)) {
                        seq_ids.push_back(cur);
                    }
                }
            }

            const llama_pos pos     = cells.pos_get(i);
            const uint32_t n_seq_id = seq_ids.size();

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (has_cell_ext()) {
                const llama_kv_cell_ext ext = cells.ext_get(i);
                io.write(&ext, sizeof(ext));
            }

            for (const auto & seq_id : seq_ids) {
                io.write(&seq_id, sizeof(seq_id));
            }
        }
    }
}

void llama_kv_cache::state_write_data(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id) const {
    if (oasis_enabled) {
        auto write_single_slot_pools = [&](int32_t slot_id) {
            if (is_oasis_slot_poisoned(slot_id)) {
                throw std::runtime_error(format("OasisKV state_write_data: slot %d is poisoned after an earlier backend failure", slot_id));
            }
            const uint32_t n_pools = (uint32_t) oasis_pools.size();
            io.write(&n_pools, sizeof(n_pools));
            for (const auto & dp : oasis_pools) {
                if (!dp || !dp->pool || !dp->api || !dp->api->state_export_slot || !dp->api->state_free) {
                    throw std::runtime_error("OasisKV state_write_data: uninitialized pool or missing state_export_slot API");
                }
                char err_buf[512] = {};
                if (io.is_dummy() && dp->api->state_export_slot_size) {
                    size_t blob_size = 0;
                    if (!dp->api->state_export_slot_size(dp->pool, slot_id, &blob_size, err_buf, sizeof(err_buf))) {
                        if (slot_id >= 0 && (size_t) slot_id < oasis_slot_poisoned.size()) {
                            oasis_slot_poisoned[slot_id] = 1;
                        }
                        throw std::runtime_error(format("OasisKV state_export_slot_size(%s, slot=%d) failed: %s",
                                dp->dev_name.c_str(), slot_id, err_buf));
                    }
                    const uint64_t blob_size_u64 = (uint64_t) blob_size;
                    io.write(&blob_size_u64, sizeof(blob_size_u64));
                    if (blob_size > 0) {
                        io.write(nullptr, blob_size);
                    }
                    continue;
                }
                uint8_t * blob      = nullptr;
                size_t    blob_size = 0;
                if (!dp->api->state_export_slot(dp->pool, slot_id, &blob, &blob_size, err_buf, sizeof(err_buf))) {
                    if (slot_id >= 0 && (size_t) slot_id < oasis_slot_poisoned.size()) {
                        oasis_slot_poisoned[slot_id] = 1;
                    }
                    throw std::runtime_error(format("OasisKV state_export_slot(%s, slot=%d) failed: %s",
                            dp->dev_name.c_str(), slot_id, err_buf));
                }
                const uint64_t blob_size_u64 = (uint64_t) blob_size;
                try {
                    io.write(&blob_size_u64, sizeof(blob_size_u64));
                    if (blob_size > 0) {
                        io.write(blob, blob_size);
                    }
                } catch (...) {
                    dp->api->state_free(blob);
                    throw;
                }
                dp->api->state_free(blob);
            }
        };

        // Single-slot save (seq_id >= 0, or non-unified stream cr.strm, or n_seq_max == 1):
        // preserves exact "OKVS" wire format for llama-server prompt cache compatibility.
        if (seq_id >= 0 || n_stream > 1 || n_seq_max == 1) {
            const int32_t target_slot = (seq_id >= 0) ? (int32_t) seq_id : (int32_t) cr.strm;
            if (target_slot < 0 || (uint32_t) target_slot >= n_seq_max) {
                throw std::runtime_error(format("OasisKV state_write_data: slot %d out of range [0, %u)", target_slot, n_seq_max));
            }
            const uint32_t oasis_magic = 0x53564B4Fu; // "OKVS"
            io.write(&oasis_magic, sizeof(oasis_magic));
            write_single_slot_pools(target_slot);
            return;
        }

        // Whole-context unified multi-slot save (seq_id == -1 && n_stream == 1 && n_seq_max > 1):
        // write every slot present in v_cells[0] under "OKV2".
        const auto & cells = v_cells[cr.strm];
        std::vector<bool> slot_present(n_seq_max, false);
        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (cells.is_empty(i)) {
                continue;
            }
            for (uint32_t s = 0; s < n_seq_max; ++s) {
                if (cells.seq_has(i, (llama_seq_id) s)) {
                    slot_present[s] = true;
                }
            }
        }
        std::vector<uint32_t> active_slots;
        for (uint32_t s = 0; s < n_seq_max; ++s) {
            if (slot_present[s]) {
                active_slots.push_back(s);
            }
        }
        const uint32_t oasis_magic_multi = 0x32564B4Fu; // "OKV2"
        const uint32_t n_active = (uint32_t) active_slots.size();
        io.write(&oasis_magic_multi, sizeof(oasis_magic_multi));
        io.write(&n_active, sizeof(n_active));
        for (uint32_t s : active_slots) {
            io.write(&s, sizeof(s));
            write_single_slot_pools((int32_t) s);
        }
        return;
    }
    const auto & cells = v_cells[cr.strm];

    const uint32_t v_trans = this->v_trans ? 1 : 0;
    const uint32_t n_layer = layers.size();

    io.write(&v_trans, sizeof(v_trans));
    io.write(&n_layer, sizeof(n_layer));
    io.write(&n_rot_k, sizeof(n_rot_k));
    io.write(&n_rot_v, sizeof(n_rot_v));

    const uint32_t kv_size_s = cells.size();

    // Iterate and write all the keys first, each row is a cell
    // Get whole range at a time
    for (uint32_t ikv = 0; ikv < layers.size(); ++ikv) {
        const auto & layer = layers[ikv];
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        if (kv_ssd_enabled && ssd_tier) {
            const int32_t k_type_i = (int32_t) type_k_val;
            io.write(&k_type_i, sizeof(k_type_i));

            const uint64_t k_size_row = ggml_row_size(type_k_val, n_embd_k_gqa);
            io.write(&k_size_row, sizeof(k_size_row));

            std::vector<uint8_t> buf;
            for (const auto & range : cr.data) {
                const size_t range_size = range.second - range.first;
                buf.resize(range_size * k_size_row);
                const uint32_t g0 = cr.strm * kv_size_s + range.first;
                const uint32_t g1 = cr.strm * kv_size_s + range.second;
                const bool ok = ssd_tier->read_cell_range(ikv, false, g0, g1, buf.data());
                GGML_ASSERT(ok && "llama_kv_ssd_tier::read_cell_range(K) failed");
                io.write(buf.data(), buf.size());
            }
            continue;
        }

        auto * k = layer.k_stream[cr.strm];

        // Write key type
        const int32_t k_type_i = (int32_t) k->type;
        io.write(&k_type_i, sizeof(k_type_i));

        // Write row size of key
        const uint64_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        io.write(&k_size_row, sizeof(k_size_row));

        // Read each range of cells of k_size length and write out
        for (const auto & range : cr.data) {
            const size_t range_size = range.second - range.first;
            const size_t buf_size = range_size * k_size_row;
            io.write_tensor(k, range.first * k_size_row, buf_size);
        }
    }

    if (!v_trans) {
        for (uint32_t ikv = 0; ikv < layers.size(); ++ikv) {
            const auto & layer = layers[ikv];
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            if (kv_ssd_enabled && ssd_tier) {
                const int32_t v_type_i = (int32_t) type_v_val;
                io.write(&v_type_i, sizeof(v_type_i));

                const uint64_t v_size_row = ggml_row_size(type_v_val, n_embd_v_gqa);
                io.write(&v_size_row, sizeof(v_size_row));

                std::vector<uint8_t> buf;
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    buf.resize(range_size * v_size_row);
                    const uint32_t g0 = cr.strm * kv_size_s + range.first;
                    const uint32_t g1 = cr.strm * kv_size_s + range.second;
                    const bool ok = ssd_tier->read_cell_range(ikv, true, g0, g1, buf.data());
                    GGML_ASSERT(ok && "llama_kv_ssd_tier::read_cell_range(V) failed");
                    io.write(buf.data(), buf.size());
                }
                continue;
            }

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write row size of value
            const uint64_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            io.write(&v_size_row, sizeof(v_size_row));

            // Read each range of cells of v_size length and write out
            for (const auto & range : cr.data) {
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * v_size_row;
                io.write_tensor(v, range.first * v_size_row, buf_size);
            }
        }
    } else {
        // When v is transposed, we also need the element size and get the element ranges from each row
        const uint32_t kv_size = cells.size();

        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write element size
            const uint32_t v_size_el = ggml_type_size(v->type);
            io.write(&v_size_el, sizeof(v_size_el));

            // Write GQA embedding size
            io.write(&n_embd_v_gqa, sizeof(n_embd_v_gqa));

            // For each row, we get the element values of each cell
            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                // Read each range of cells of v_size_el length and write out
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * kv_size) * v_size_el;
                    const size_t buf_size = range_size * v_size_el;
                    io.write_tensor(v, src_offset, buf_size);
                }
            }
        }
    }
}

bool llama_kv_cache::state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, slot_info & sinfo, llama_seq_id dest_seq_id, const slot_info * sinfo_in) {
    auto & cells = v_cells[strm];
    auto & head  = v_heads[strm];

    if (dest_seq_id != -1) {
        // single sequence
        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        if (!seq_rm(dest_seq_id, -1, -1) && oasis_enabled) {
            LLAMA_LOG_ERROR("%s: OasisKV failed to clear destination slot %d before restore\n", __func__, dest_seq_id);
            return false;
        }

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        ubatch.seq_id_unq[0] = dest_seq_id;

        // the ext as it was saved, to put back after apply_ubatch()
        std::vector<llama_kv_cell_ext> exts;
        if (has_cell_ext()) {
            exts.resize(cell_count);
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 1) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            if (oasis_enabled && pos < 0) {
                LLAMA_LOG_ERROR("%s: OasisKV invalid negative cell pos %d in state_read_meta\n", __func__, pos);
                return false;
            }

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));

                if (hparams.n_pos_per_embd() > 1) {
                    ubatch.pos[i + ubatch.n_tokens]   = ext.y;
                    ubatch.pos[i + ubatch.n_tokens*2] = ext.x;
                }

                // apply_ubatch() below restores ext.tok from the ubatch tokens
                ubatch.token[i] = ext.tok;

                exts[i] = ext;
            }

            // read the sequence id, but directly discard it - we will use dest_seq_id instead
            {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));
            }

            ubatch.pos[i]      = pos;
            ubatch.n_seq_id[i] = n_seq_id;
            ubatch.seq_id[i]   = &dest_seq_id;
        }

        if (sinfo_in) {
            // this cache mirrors another one, so it takes that cache's layout instead of searching for its own cells
            if (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count) {
                LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                        sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
                return false;
            }

            sinfo = *sinfo_in;

            // the layout is cell indices, so it means the same in both caches only while their streams line up
            sinfo.s0 = strm;
            sinfo.s1 = strm;
            sinfo.strm[0] = strm;

            // seq_rm above freed exactly the cells this sequence held
            // anything else in the way is a cache that had already drifted, which this restore must not hide
            for (uint32_t i = 0; i < cell_count; ++i) {
                const uint32_t idx = sinfo.idxs[0][i];

                if (idx >= cells.size() || !cells.is_empty(idx)) {
                    LLAMA_LOG_ERROR("%s: cell %u of the mirrored slot layout is not free\n", __func__, idx);
                    return false;
                }
            }
        } else {
            sinfo = find_slot(ubatch, false);
            if (sinfo.empty()) {
                LLAMA_LOG_ERROR("%s: failed to find %d available cells in kv cache\n", __func__,  cell_count);
                return false;
            }
        }

        // note: apply_ubatch() rebuilds llama_kv_cell_ext from the ubatch
        //       only ext.tok and the M-RoPE 2D position round-trip through it
        //       see: https://github.com/ggml-org/llama.cpp/pull/16825#issuecomment-3460868350
        apply_ubatch(sinfo, ubatch);

        // apply_ubatch() takes the 2D position from the ubatch, and that ubatch is built with this
        // cache's own n_pos_per_embd. a cache that does not use M-RoPE itself but mirrors one that
        // does (the qwen4exp QSA indexer) would drop x and y. put the saved ext back instead, which
        // is what the whole-context path below already does.
        for (uint32_t i = 0; i < (uint32_t) exts.size(); ++i) {
            cells.ext_set(sinfo.idxs[0][i], exts[i]);
        }

        LLAMA_LOG_DEBUG("%s: cell_count = %d, dest_seq_id = %d\n", __func__, cell_count, dest_seq_id);

        // DEBUG CHECK: verify that all cells were allocated and have correct seq_id and pos values
        GGML_ASSERT(sinfo.n_stream() == 1);
        GGML_ASSERT(sinfo.idxs[0].size() == cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            const uint32_t idx = sinfo.idxs[0][i];
            GGML_ASSERT(cells.pos_get(idx) == ubatch.pos[i]);
            GGML_ASSERT(cells.seq_has(idx, dest_seq_id));
        }
    } else {
        // whole KV cache restore

        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        // the cells go in from 0, so a mirrored cache lands on the same ones as long as it restores the same count. the layout itself carries no more information here
        if (sinfo_in && (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count)) {
            LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                    sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
            return false;
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (oasis_enabled && pos < 0) {
                LLAMA_LOG_ERROR("%s: OasisKV invalid negative cell pos %d in state_read_meta\n", __func__, pos);
                return false;
            }

            cells.pos_set(i, pos);

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));
                cells.ext_set(i, ext);
            }

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, n_seq_max);
                    return false;
                }

                cells.seq_add(i, seq_id);
            }
        }

        // Create contiguous slot_info for whole cache restore
        sinfo.s0 = strm;
        sinfo.s1 = strm;
        sinfo.resize(1);
        sinfo.strm[0] = strm;
        sinfo.idxs[0].resize(cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            sinfo.idxs[0][i] = i;
        }

        head = 0;
    }

    return true;
}

bool llama_kv_cache::state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo, llama_seq_id dest_seq_id) {
    if (oasis_enabled) {
        auto read_single_slot_pools = [&](int32_t slot_id) -> bool {
            if (slot_id < 0 || (uint32_t) slot_id >= n_seq_max) {
                LLAMA_LOG_ERROR("%s: OasisKV state_read_data slot %d out of range [0, %u)\n", __func__, slot_id, n_seq_max);
                return false;
            }
            uint32_t n_pools = 0;
            io.read(&n_pools, sizeof(n_pools));
            if (n_pools != oasis_pools.size()) {
                LLAMA_LOG_ERROR("%s: OasisKV pool count mismatch (%u != %zu)\n", __func__, n_pools, oasis_pools.size());
                return false;
            }
            for (auto & dp : oasis_pools) {
                if (!dp || !dp->pool || !dp->api || !dp->api->state_import_slot) {
                    LLAMA_LOG_ERROR("%s: OasisKV uninitialized pool or missing state_import_slot API\n", __func__);
                    return false;
                }
                uint64_t blob_size_u64 = 0;
                io.read(&blob_size_u64, sizeof(blob_size_u64));
                if (blob_size_u64 < 64u || blob_size_u64 > (1ULL << 36)) {
                    LLAMA_LOG_ERROR("%s: OasisKV invalid OKVS1 blob size (%llu)\n", __func__, (unsigned long long) blob_size_u64);
                    return false;
                }
                std::vector<uint8_t> buf((size_t) blob_size_u64);
                io.read(buf.data(), buf.size());

                dp->scratch_k_buf.reset();
                dp->scratch_v_buf.reset();
                dp->scratch_k_ptr      = nullptr;
                dp->scratch_v_ptr      = nullptr;
                dp->scratch_cap_tokens = 0;

                char err_buf[512] = {};
                if (!dp->api->state_import_slot(dp->pool, slot_id, buf.data(), buf.size(), err_buf, sizeof(err_buf))) {
                    LLAMA_LOG_ERROR("%s: OasisKV state_import_slot(%s, slot=%d) failed: %s\n",
                            __func__, dp->dev_name.c_str(), slot_id, err_buf);
                    if ((size_t) slot_id < oasis_slot_poisoned.size()) {
                        oasis_slot_poisoned[slot_id] = 1;
                    }
                    return false;
                }
            }
            if ((size_t) slot_id < oasis_slot_poisoned.size()) {
                oasis_slot_poisoned[slot_id] = 0;
            }
            return true;
        };

        uint32_t oasis_magic = 0;
        io.read(&oasis_magic, sizeof(oasis_magic));
        if (oasis_magic == 0x53564B4Fu) { // "OKVS" single-slot
            const int32_t target_slot = (dest_seq_id >= 0) ? (int32_t) dest_seq_id : (int32_t) strm;
            return read_single_slot_pools(target_slot);
        }
        if (oasis_magic == 0x32564B4Fu) { // "OKV2" whole-context unified multi-slot
            if (dest_seq_id >= 0) {
                LLAMA_LOG_ERROR("%s: cannot restore multi-slot OKV2 state into single seq_id %d\n", __func__, dest_seq_id);
                return false;
            }
            uint32_t n_active = 0;
            io.read(&n_active, sizeof(n_active));
            if (n_active > n_seq_max) {
                LLAMA_LOG_ERROR("%s: OasisKV OKV2 active slot count %u exceeds n_seq_max %u\n", __func__, n_active, n_seq_max);
                return false;
            }
            std::vector<bool> restored_slots(n_seq_max, false);
            for (uint32_t i = 0; i < n_active; ++i) {
                uint32_t sid = 0;
                io.read(&sid, sizeof(sid));
                if (sid >= n_seq_max) {
                    LLAMA_LOG_ERROR("%s: OasisKV OKV2 slot_id %u out of range [0, %u)\n", __func__, sid, n_seq_max);
                    return false;
                }
                if (restored_slots[sid]) {
                    LLAMA_LOG_ERROR("%s: OasisKV OKV2 duplicate slot_id %u\n", __func__, sid);
                    return false;
                }
                restored_slots[sid] = true;
                if (!read_single_slot_pools((int32_t) sid)) {
                    return false;
                }
            }
            // Verify restored OKV2 slot set exactly matches active sequence IDs in restored cell metadata.
            const auto & meta_cells = v_cells[strm];
            std::vector<bool> meta_slots(n_seq_max, false);
            for (uint32_t i = 0; i < meta_cells.size(); ++i) {
                if (meta_cells.is_empty(i)) {
                    continue;
                }
                for (uint32_t s = 0; s < n_seq_max; ++s) {
                    if (meta_cells.seq_has(i, (llama_seq_id) s)) {
                        meta_slots[s] = true;
                    }
                }
            }
            for (uint32_t s = 0; s < n_seq_max; ++s) {
                if (meta_slots[s] != restored_slots[s]) {
                    LLAMA_LOG_ERROR("%s: OasisKV OKV2 slot %u mismatch between cell metadata (%d) and pool blob (%d)\n",
                            __func__, s, (int) meta_slots[s], (int) restored_slots[s]);
                    return false;
                }
            }
            return true;
        }
        LLAMA_LOG_ERROR("%s: OasisKV state magic mismatch (got 0x%08x, expected 0x53564B4F or 0x32564B4F)\n",
                __func__, oasis_magic);
        return false;
    }
    auto & cells = v_cells[strm];

    // batch the scatter reads per contiguous run of destination indices
    // from inclusive, to exclusive - same convention as cell_ranges_t
    // contiguous cells yield a single run covering the whole block
    struct cell_run { uint32_t from; uint32_t to; };
    std::vector<cell_run> runs;
    if (cell_count > 0) {
        const auto & idxs = sinfo.idxs[0];
        uint32_t i0 = 0;
        while (i0 < cell_count) {
            uint32_t i1 = i0 + 1;
            while (i1 < cell_count && idxs[i1] == idxs[i1 - 1] + 1) {
                ++i1;
            }
            runs.push_back({idxs[i0], idxs[i1 - 1] + 1});
            i0 = i1;
        }
    }

    uint32_t v_trans;
    uint32_t n_layer;
    uint32_t n_rot_k_ref;
    uint32_t n_rot_v_ref;

    io.read(&v_trans, sizeof(v_trans));
    io.read(&n_layer, sizeof(n_layer));
    io.read(&n_rot_k_ref, sizeof(n_rot_k_ref));
    io.read(&n_rot_v_ref, sizeof(n_rot_v_ref));

    if (n_layer != layers.size()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, (uint32_t) layers.size());
        return false;
    }

    if (cell_count > cells.size()) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, cells.size());
        return false;
    }

    if (this->v_trans != (bool) v_trans) {
        LLAMA_LOG_ERROR("%s: incompatible V transposition\n", __func__);
        return false;
    }

    if (n_rot_k_ref != n_rot_k) {
        LLAMA_LOG_ERROR("%s: incompatible key rotation (%u instead of %u)\n", __func__, n_rot_k_ref, n_rot_k);
        return false;
    }

    if (n_rot_v_ref != n_rot_v) {
        LLAMA_LOG_ERROR("%s: incompatible value rotation (%u instead of %u)\n", __func__, n_rot_v_ref, n_rot_v);
        return false;
    }

    const uint32_t kv_size_s = cells.size();

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (uint32_t ikv = 0; ikv < layers.size(); ++ikv) {
        const auto & layer = layers[ikv];
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        if (kv_ssd_enabled && ssd_tier) {
            int32_t k_type_i_ref;
            io.read(&k_type_i_ref, sizeof(k_type_i_ref));
            const int32_t k_type_i = (int32_t) type_k_val;
            if (k_type_i != k_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched key type (%d != %d, layer %d)\n", __func__, k_type_i, k_type_i_ref, il);
                return false;
            }
            uint64_t k_size_row_ref;
            io.read(&k_size_row_ref, sizeof(k_size_row_ref));
            const size_t k_size_row = ggml_row_size(type_k_val, n_embd_k_gqa);
            if (k_size_row != k_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, k_size_row, (size_t) k_size_row_ref, il);
                return false;
            }
            std::vector<uint8_t> buf;
            for (const auto & r : runs) {
                const size_t n_bytes = (size_t) (r.to - r.from) * k_size_row;
                buf.resize(n_bytes);
                io.read(buf.data(), n_bytes);
                const uint32_t g0 = strm * kv_size_s + r.from;
                const uint32_t g1 = strm * kv_size_s + r.to;
                if (!ssd_tier->write_cell_range(ikv, false, g0, g1, buf.data())) {
                    return false;
                }
            }
            continue;
        }

        auto * k = layer.k_stream[strm];

        // Read type of key
        int32_t k_type_i_ref;
        io.read(&k_type_i_ref, sizeof(k_type_i_ref));
        const int32_t k_type_i = (int32_t) k->type;
        if (k_type_i != k_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key type (%d != %d, layer %d)\n", __func__, k_type_i, k_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t k_size_row_ref;
        io.read(&k_size_row_ref, sizeof(k_size_row_ref));
        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        if (k_size_row != k_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, k_size_row, (size_t) k_size_row_ref, il);
            return false;
        }

        for (const auto & r : runs) {
            io.read_tensor(k, (size_t) r.from * k_size_row, (size_t) (r.to - r.from) * k_size_row);
        }
    }

    if (!this->v_trans) {
        for (uint32_t ikv = 0; ikv < layers.size(); ++ikv) {
            const auto & layer = layers[ikv];
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            if (kv_ssd_enabled && ssd_tier) {
                int32_t v_type_i_ref;
                io.read(&v_type_i_ref, sizeof(v_type_i_ref));
                const int32_t v_type_i = (int32_t) type_v_val;
                if (v_type_i != v_type_i_ref) {
                    LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                    return false;
                }
                uint64_t v_size_row_ref;
                io.read(&v_size_row_ref, sizeof(v_size_row_ref));
                const size_t v_size_row = ggml_row_size(type_v_val, n_embd_v_gqa);
                if (v_size_row != v_size_row_ref) {
                    LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, v_size_row, (size_t) v_size_row_ref, il);
                    return false;
                }
                std::vector<uint8_t> buf;
                for (const auto & r : runs) {
                    const size_t n_bytes = (size_t) (r.to - r.from) * v_size_row;
                    buf.resize(n_bytes);
                    io.read(buf.data(), n_bytes);
                    const uint32_t g0 = strm * kv_size_s + r.from;
                    const uint32_t g1 = strm * kv_size_s + r.to;
                    if (!ssd_tier->write_cell_range(ikv, true, g0, g1, buf.data())) {
                        return false;
                    }
                }
                continue;
            }

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t v_size_row_ref;
            io.read(&v_size_row_ref, sizeof(v_size_row_ref));
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            if (v_size_row != v_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, v_size_row, (size_t) v_size_row_ref, il);
                return false;
            }

            for (const auto & r : runs) {
                io.read_tensor(v, (size_t) r.from * v_size_row, (size_t) (r.to - r.from) * v_size_row);
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t v_size_el_ref;
            io.read(&v_size_el_ref, sizeof(v_size_el_ref));
            const size_t v_size_el = ggml_type_size(v->type);
            if (v_size_el != v_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value element size (%zu != %zu, layer %d)\n", __func__, v_size_el, (size_t) v_size_el_ref, il);
                return false;
            }

            // Read GQA embedding size
            uint32_t n_embd_v_gqa_ref;
            io.read(&n_embd_v_gqa_ref, sizeof(n_embd_v_gqa_ref));
            if (n_embd_v_gqa != n_embd_v_gqa_ref) {
                LLAMA_LOG_ERROR("%s: mismatched GQA embedding size (%u != %u, layer %d)\n", __func__, n_embd_v_gqa, n_embd_v_gqa_ref, il);
                return false;
            }

            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                for (const auto & r : runs) {
                    const size_t dst_offset = ((size_t) r.from + j * cells.size()) * v_size_el;
                    io.read_tensor(v, dst_offset, (size_t) (r.to - r.from) * v_size_el);
                }
            }
        }
    }

    return true;
}

void llama_kv_cache::state_clear(llama_seq_id seq_id) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const uint32_t strm = seq_to_stream[seq_id];

    const auto & cells = v_cells[strm];

    slot_info sinfo;
    sinfo.s0 = strm;
    sinfo.s1 = strm;
    sinfo.resize(1);
    sinfo.strm[0] = strm;

    // a cell that another sequence still uses keeps its data
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_has(i, seq_id) && cells.seq_count(i) == 1) {
            sinfo.idxs[0].push_back(i);
        }
    }

    state_clear(seq_id, strm, sinfo);
}

// the cleared ranges mirror the write pattern of state_read_data() - keep both in sync
void llama_kv_cache::state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo) {
    if (seq_id == -1) {
        clear(true);
        return;
    }
    if (oasis_enabled) {
        seq_rm(seq_id, -1, -1);
        oasis_reset_slot((int32_t) seq_id);
        return;
    }

    seq_rm(seq_id, -1, -1);

    // zero the K/V data of the failed restore attempt - the attention can still read the data of free cells
    if (sinfo.empty() || sinfo.size() == 0) {
        return;
    }

    const auto & cells = v_cells[strm];

    const uint32_t cell_count = sinfo.size();

    const bool is_contiguous = sinfo.is_contiguous();

    if (kv_ssd_enabled && ssd_tier) {
        const uint32_t kv_size_s = cells.size();
        for (uint32_t ikv = 0; ikv < layers.size(); ++ikv) {
            if (is_contiguous) {
                const uint32_t g0 = strm * kv_size_s + sinfo.head();
                ssd_tier->write_cell_range(ikv, false, g0, g0 + cell_count, nullptr);
                ssd_tier->write_cell_range(ikv, true,  g0, g0 + cell_count, nullptr);
            } else {
                for (uint32_t i = 0; i < cell_count; ++i) {
                    const uint32_t g0 = strm * kv_size_s + sinfo.idxs[0][i];
                    ssd_tier->write_cell_range(ikv, false, g0, g0 + 1, nullptr);
                    ssd_tier->write_cell_range(ikv, true,  g0, g0 + 1, nullptr);
                }
            }
        }
        return;
    }

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[strm];

        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);

        if (is_contiguous) {
            ggml_backend_tensor_memset(k, 0, sinfo.head() * k_size_row, cell_count * k_size_row);
        } else {
            for (uint32_t i = 0; i < cell_count; ++i) {
                ggml_backend_tensor_memset(k, 0, sinfo.idxs[0][i] * k_size_row, k_size_row);
            }
        }
    }

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

        auto * v = layer.v_stream[strm];
        if (!v) {
            continue;
        }

        if (!v_trans) {
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);

            if (is_contiguous) {
                ggml_backend_tensor_memset(v, 0, sinfo.head() * v_size_row, cell_count * v_size_row);
            } else {
                for (uint32_t i = 0; i < cell_count; ++i) {
                    ggml_backend_tensor_memset(v, 0, sinfo.idxs[0][i] * v_size_row, v_size_row);
                }
            }
        } else {
            const size_t v_size_el = ggml_type_size(v->type);

            if (is_contiguous) {
                const uint32_t h = sinfo.head();

                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    ggml_backend_tensor_memset(v, 0, (h + j * cells.size()) * v_size_el, cell_count * v_size_el);
                }
            } else {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    for (uint32_t i = 0; i < cell_count; ++i) {
                        ggml_backend_tensor_memset(v, 0, (sinfo.idxs[0][i] + j * cells.size()) * v_size_el, v_size_el);
                    }
                }
            }
        }
    }
}

//
// llama_kv_cache_context
//

llama_kv_cache_context::llama_kv_cache_context(llama_memory_status status) : status(status) {}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv) {
    if (kv->is_oasis_enabled()) {
        n_kv      = kv->get_oasis_hot_kv_len();
        n_kv_rows = 0;
    } else {
        n_kv = kv->get_size();

        // worst case for graph reservation, only a unified cache splits into per-sequence lists
        n_kv_rows = kv->get_n_stream() == 1 ? n_kv : 0;
    }

    const uint32_t n_stream = kv->get_n_stream();

    // create a dummy slot info - the actual data is irrelevant. we just need to build the graph
    sinfos.resize(1);
    sinfos[0].s0 = 0;
    sinfos[0].s1 = n_stream - 1;
    sinfos[0].idxs.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        sinfos[0].strm.push_back(s);
        sinfos[0].idxs[s].resize(1, 0);
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_context * lctx,
        bool do_shift,
        stream_copy_info sc_info) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), lctx(lctx), do_shift(do_shift), sc_info(std::move(sc_info)) {
    if (!do_shift && this->sc_info.empty()) {
        status = LLAMA_MEMORY_STATUS_NO_UPDATE;
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_kv_cache::slot_info_vec_t sinfos,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), sinfos(std::move(sinfos)), ubatches(std::move(ubatches)) {
}

llama_kv_cache_context::~llama_kv_cache_context() = default;

bool llama_kv_cache_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_cur >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is a KV cache update
    if (ubatches.empty()) {
        kv->update(lctx, do_shift, sc_info);

        return true;
    }

    kv->apply_ubatch(sinfos[i_cur], ubatches[i_cur]);
    n_kv      = kv->get_n_kv(sinfos[i_cur]);
    n_kv_rows = kv->get_n_kv_rows(ubatches[i_cur]);

    return true;
}

llama_memory_status llama_kv_cache_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_cur];
}

uint32_t llama_kv_cache_context::get_n_kv() const {
    return n_kv;
}

uint32_t llama_kv_cache_context::get_n_kv_rows() const {
    return n_kv_rows;
}

ggml_type llama_kv_cache_context::type_k() const {
    return kv->type_k();
}

ggml_type llama_kv_cache_context::type_v() const {
    return kv->type_v();
}

bool llama_kv_cache_context::is_kv_ssd() const {
    return kv->is_kv_ssd();
}

llama_kv_ssd_tier * llama_kv_cache_context::get_ssd_tier() const {
    return kv->get_ssd_tier();
}

int32_t llama_kv_cache_context::get_ssd_layer_idx(int32_t il) const {
    return kv->get_ssd_layer_idx(il);
}

ggml_tensor * llama_kv_cache_context::get_k(ggml_context * ctx, int32_t il) const {
    return kv->get_k(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::get_v(ggml_context * ctx, int32_t il) const {
    return kv->get_v(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::get_k_scale(int32_t il) const {
    return kv->get_k_scale(il);
}

ggml_tensor * llama_kv_cache_context::get_v_scale(int32_t il) const {
    return kv->get_v_scale(il);
}

ggml_tensor * llama_kv_cache_context::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    return kv->cpy_k(ctx, k_cur, k_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const {
    return kv->cpy_v(ctx, v_cur, v_idxs, il, sinfos[i_cur]);
}

bool llama_kv_cache_context::is_oasis_enabled() const {
    return kv->is_oasis_enabled();
}

bool llama_kv_cache_context::is_oasis_layer(int32_t il) const {
    return kv->is_oasis_layer(il);
}

bool llama_kv_cache_context::is_oasis_shared_layer(int32_t il) const {
    return kv->is_oasis_shared_layer(il);
}

int32_t llama_kv_cache_context::get_oasis_hot_kv_len() const {
    return kv->get_oasis_hot_kv_len();
}

bool llama_kv_cache_context::is_oasis_decode_ubatch(const llama_ubatch & ubatch) const {
    return kv->is_oasis_decode_ubatch(ubatch);
}

bool llama_kv_cache_context::is_oasis_verify_ubatch(const llama_ubatch & ubatch) const {
    return kv->is_oasis_verify_ubatch(ubatch);
}

bool llama_kv_cache_context::can_reuse_oasis_graph(const llama_ubatch & ubatch) const {
    return kv->can_reuse_oasis_graph(ubatch);
}

void llama_kv_cache_context::record_oasis_graph(const llama_ubatch & ubatch, bool is_decode) const {
    kv->record_oasis_graph(ubatch, is_decode);
}

void llama_kv_cache_context::set_oasis_step(const llama_ubatch * ubatch, bool causal_attn) const {
    kv->set_oasis_step(ubatch, causal_attn);
}

ggml_tensor * llama_kv_cache_context::get_oasis_hot_k(int32_t il) const {
    return kv->get_oasis_hot_k(il);
}

ggml_tensor * llama_kv_cache_context::get_oasis_hot_v(int32_t il) const {
    return kv->get_oasis_hot_v(il);
}

ggml_tensor * llama_kv_cache_context::get_oasis_hot_rel_pos(int32_t il) const {
    return kv->get_oasis_hot_rel_pos(il);
}

void llama_kv_cache_context::build_oasis_decode_append(
        ggml_context * ctx, int32_t il, const llama_ubatch & ubatch,
        ggml_tensor * q_cur, ggml_tensor * k_cur, ggml_tensor * v_cur,
        ggml_tensor ** out_k, ggml_tensor ** out_v, ggml_tensor ** out_mask, ggml_tensor ** out_rel_pos) const {
    kv->build_oasis_decode_append(ctx, il, ubatch, q_cur, k_cur, v_cur, out_k, out_v, out_mask, out_rel_pos);
}

ggml_tensor * llama_kv_cache_context::build_oasis_decode_lookahead(ggml_context * ctx, int32_t il, ggml_tensor * attn_out, ggml_tensor * q_cur) const {
    return kv->build_oasis_decode_lookahead(ctx, il, attn_out, q_cur);
}

void llama_kv_cache_context::build_oasis_verify_prepare(
        ggml_context * ctx, int32_t il, const llama_ubatch & ubatch,
        ggml_tensor * q_cur, ggml_tensor * k_cur, ggml_tensor * v_cur,
        ggml_tensor ** out_k, ggml_tensor ** out_v, ggml_tensor ** out_mask, ggml_tensor ** out_rel_pos) const {
    kv->build_oasis_verify_prepare(ctx, il, ubatch, q_cur, k_cur, v_cur, out_k, out_v, out_mask, out_rel_pos);
}

ggml_tensor * llama_kv_cache_context::build_oasis_verify_commit(
        ggml_context * ctx, int32_t il, ggml_tensor * attn_out,
        ggml_tensor * q_cur, ggml_tensor * k_cur, ggml_tensor * v_cur) const {
    return kv->build_oasis_verify_commit(ctx, il, attn_out, q_cur, k_cur, v_cur);
}

void llama_kv_cache_context::build_oasis_prefill_materialize(ggml_context * ctx, int32_t il, ggml_tensor * q_cur, ggml_tensor * k_cur, ggml_tensor * v_cur, int64_t total_kv_len, ggml_tensor ** out_k, ggml_tensor ** out_v) const {
    kv->build_oasis_prefill_materialize(ctx, il, q_cur, k_cur, v_cur, total_kv_len, out_k, out_v);
}

ggml_tensor * llama_kv_cache_context::build_oasis_prefill_mask(ggml_context * ctx, int32_t il, ggml_tensor * k_mat, int64_t n_tokens, int64_t total_kv_len) const {
    return kv->build_oasis_prefill_mask(ctx, il, k_mat, n_tokens, total_kv_len);
}

ggml_tensor * llama_kv_cache_context::build_oasis_prefill_rel_pos(ggml_context * ctx, int32_t il, ggml_tensor * k_mat, int64_t n_tokens, int64_t total_kv_len) const {
    return kv->build_oasis_prefill_rel_pos(ctx, il, k_mat, n_tokens, total_kv_len);
}

ggml_tensor * llama_kv_cache_context::build_oasis_prefill_commit(ggml_context * ctx, int32_t il, ggml_tensor * attn_out, ggml_tensor * q_cur, ggml_tensor * k_cur, ggml_tensor * v_cur) const {
    return kv->build_oasis_prefill_commit(ctx, il, attn_out, q_cur, k_cur, v_cur);
}

ggml_tensor * llama_kv_cache_context::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_k_idxs(ctx, ubatch);
}

ggml_tensor * llama_kv_cache_context::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_v_idxs(ctx, ubatch);
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_k_rot() const {
    return kv->get_k_rot();
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_v_rot() const {
    return kv->get_v_rot();
}

void llama_kv_cache_context::set_input_k_shift(ggml_tensor * dst) const {
    kv->set_input_k_shift(dst);
}

void llama_kv_cache_context::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_k_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_v_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    kv->set_input_attn_mask(attn_mask, ubatch, causal_attn);
}

void llama_kv_cache_context::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_pos_bucket(dst, ubatch);
}

void llama_kv_cache_context::set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        const llama_ubatch * ubatch, uint32_t kpool) const {
    kv->set_input_kpool(pool_idxs, pool_pos, pool_mask, tail_idxs, ubatch, sinfos[i_cur], kpool, n_kv);
}

void llama_kv_cache_context::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    kv->set_input_relative_pos(dst, ubatch, extent);
}

void llama_kv_cache_context::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    kv->get_prev_tokens(ubatch, n, res);
}
