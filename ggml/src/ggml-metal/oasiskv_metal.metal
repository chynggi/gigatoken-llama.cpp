// ============================================================================
// OasisKV Metal Kernel Library (MSL 2.4, Apple5 / Mac2 / Apple7+ compatible)
// ============================================================================
//
// Self-contained Metal Shading Language port of the OasisKV CUDA core
// (`../oasiskv_ggml_cuda.cu`). One file, three consumers:
//
//   1) `xcrun -sdk macosx metal -std=macos-metal2.4 -fno-fast-math` (offline metallib)
//   2) `MTLDevice newLibraryWithSource:` (runtime fallback, MTLLanguageVersion2_4)
//   3) Host C++ (`#define OASIS_METAL_ARGS_ONLY 1` before including) for the
//      shared kernel argument struct, and the Linux CPU emulator
//      (`#define OASIS_MSL_EMULATE 1` + `oasiskv_metal_emu.h`) for logic checks.
//
// Portability rules followed by every kernel:
//   - FP16 (`half`) only for hot slabs / masks / radii. No `bfloat` (Metal 3).
//   - No `simdgroup_matrix`, no 64-bit atomics, no Metal 3 / Apple7-only intrinsics.
//   - SIMD-group ops limited to 32-wide `simd_shuffle_xor` and `simd_ballot`.
//   - Static threadgroup memory per kernel <= 21.6 KiB (22,112 B; Apple GPU limit is 32 KiB);
//     see the `TG budget` comment on each kernel. No dynamic threadgroup memory.
//   - Every threadgroup is 1-D with 256 threads (8 SIMD-groups of 32).
//   - Every barrier is reached uniformly by all threads of the threadgroup.
//   - NaN / Inf / -0.0 handling uses bit tests, so results do not depend on the
//     compiler's math mode (we still compile with fast math disabled).
//
// Kernel inventory (host binds buffer(0) = `OasisKArgs`, the rest in order):
//   oasis_append_decode            decode token -> hot slab tail (+ Quest FP32 tail extrema, rebind)
//   oasis_append_decode_shared     Shared-KV tail layer: mirror owner's token into private hot slab
//   oasis_flush_block              block boundary: cold flush (INT8 / WHT-INT4) + ring copy +
//                                  Quest INT8 or SphereIndex INT4 seal + zero tail + rebind
//   oasis_quest_score              Shrunk-Box Quest INT8 scorer (general D, GQA max/mean, F32/F16 q)
//   oasis_sphere_score             SphereIndex INT4 WHT scorer (D in {64,128,192,256,320,512})
//   oasis_topk_select              fused radix Top-K + bitonic sort + capped LRS eviction + rebind
//   oasis_gather                   direct unified-memory cold (INT8 / WHT-INT4) -> FP16 hot slab
//   oasis_build_mask               GQA FP16 mask (shared ne[2]==1 or per-head H_q)
//   oasis_build_rel_pos            hot_rel_pos table (Inkling 2 indexed relative bias)
//   oasis_append_partial           prefill partial block -> hot slab (+ tail extrema)
//   oasis_prefill_full_blocks      prefill full blocks -> cold KV + index seal
//   oasis_prefill_populate         prefill full blocks -> sink / sparse / ring / tail hot slots
//   oasis_materialize              chunked-prefill dense K/V materialization (INT8 prefix)
//   oasis_dequant_prefix_wht4      chunked-prefill WHT-INT4 prefix materialization
//   oasis_reseed                   truncate / import: cold -> hot slab for occupied slots
//   oasis_truncate_open            truncate: zero open-slot suffix + recompute tail extrema
//   oasis_copy_u16                 generic copy (multi-slot decode gather, shared-layer mirror)
//   oasis_prefill_mask             causal FP16 prefill mask [total_kv_len, n_tokens]
//   oasis_prefill_rel_pos          prefill relative-position matrix [total_kv_len, n_tokens]
//   oasis_verify_assemble_kv       sparse MTP/speculative verify K/V assembly [H_kv, N_kv, D]
//   oasis_verify_mask_relpos       sparse verify causal FP16 mask + I32 relative-position matrix
// ============================================================================

#if !defined(OASIS_METAL_ARGS_ONLY) && !defined(OASIS_MSL_EMULATE)
#include <metal_stdlib>
using namespace metal;
#endif

#ifndef OASIS_METAL_KARGS_DEFINED
#define OASIS_METAL_KARGS_DEFINED 1
// ----------------------------------------------------------------------------
// Shared kernel arguments (identical layout in MSL and C++: 4-byte fields only).
// ----------------------------------------------------------------------------
struct OasisKArgs {
    // Geometry
    int32_t H_q, H_kv, D, B;
    int32_t W, M, sink, sparse;
    int32_t local, lstart, local_only, max_seq_len;
    int32_t head_stride, slot_stride, tok_stride, rope_dim;
    float   quest_alpha, sphere_beta;
    int32_t gqa_mode, index_mode;          // gqa: 0 max, 1 mean; index: 0 Quest, 1 Sphere
    uint32_t rmask_lo, rmask_hi;           // retrieval-head bitmask (bit h = 1 -> retrieval)
    int32_t host_quant, hk_dim;            // host: 0 INT8, 1 WHT-INT4; hk_dim = D or D/2
    int32_t mask_heads, mask_n_q_pad, n_rel_extent, seq_len;
    // Per-dispatch parameters
    int32_t step, elig_start, elig_end, cap;
    int32_t cofetch, q_f32, in_f32, flag0;
    int32_t prev_slot, prev_blk, ring_slot, new_slot;
    int32_t new_blk, blk, off, dst_slot;
    int32_t in_head_stride, in_tok_stride, in_tok_start, off_start;
    int32_t count, zero_tail, b_first, n_full;
    int32_t final_n_blks, trail, start_pos, n_tokens;
    int32_t total_kv_len, full_prefix_tokens, open_slot, open_valid;
    int32_t max_valid_blk, n_items, causal, src_off;
    int32_t dst_off, pad0, pad1, pad2;
};
#endif  // OASIS_METAL_KARGS_DEFINED

#if !defined(OASIS_METAL_ARGS_ONLY)

// Threadgroup-scope variable declaration (emulator maps this to a function-static).
#ifndef OASIS_TG
#define OASIS_TG threadgroup
#endif

// Execution + memory barriers. OASIS_BARRIER also orders device-memory accesses
// between threads of the same threadgroup (needed when one thread rewrites a
// device word another thread wrote / read before the barrier).
#define OASIS_TG_BARRIER() threadgroup_barrier(mem_flags::mem_threadgroup)
#define OASIS_BARRIER()                                   \
    do {                                                  \
        threadgroup_barrier(mem_flags::mem_device);       \
        threadgroup_barrier(mem_flags::mem_threadgroup);  \
    } while (0)

#define OASIS_TPB 256          // threads per threadgroup (all kernels)
#define OASIS_NSG 8            // SIMD-groups per threadgroup
#define OASIS_MAX_D 2048       // Quest / INT8 max head_dim
#define OASIS_MAX_SPARSE 1024  // Top-K sparse slot cap on Metal (<= 32 KiB TG memory)
#define OASIS_MAX_CAP 64       // transfer cap C

// Head dimension specialization for WHT paths (D in {64,128,192,256,320,512}).
constant int FC_D [[function_constant(0)]];

// ----------------------------------------------------------------------------
// Scalar helpers
// ----------------------------------------------------------------------------
inline bool oasis_is_ret_head(constant OasisKArgs& a, int h) {
    if (h < 0 || h >= 64) return true;
    const uint w = (h < 32) ? a.rmask_lo : a.rmask_hi;
    return ((w >> uint(h & 31)) & 1u) != 0u;
}

inline bool oasis_bits_is_nan(float x) {
    return (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u;
}

inline bool oasis_bits_is_finite(float x) {
    return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u;
}

// Valid Top-K score: retains +Inf, rejects NaN and -Inf.
inline bool oasis_valid_score(float x) {
    const uint b = as_type<uint>(x);
    return !((b & 0x7fffffffu) > 0x7f800000u) && (b != 0xff800000u);
}

// IEEE-754 float -> order-preserving uint (-0.0 canonicalized to +0.0).
inline uint oasis_ordered_u32(float f) {
    uint b = as_type<uint>(f);
    if ((b & 0x7fffffffu) == 0u) b = 0u;
    const uint m = ((b & 0x80000000u) != 0u) ? 0xffffffffu : 0x80000000u;
    return b ^ m;
}

// nextafter(x, -INFINITY) for finite x.
inline float oasis_next_down(float x) {
    const uint u = as_type<uint>(x);
    if ((u & 0x7fffffffu) == 0u) return as_type<float>(0x80000001u);
    if ((u & 0x80000000u) == 0u) return as_type<float>(u - 1u);
    return as_type<float>(u + 1u);
}

inline float oasis_effective_score(device const float* row, int b, int elig_start, bool cofetch) {
    float sc = row[b];
    if (!cofetch || b <= elig_start || !oasis_valid_score(sc)) return sc;
    const float prev = row[b - 1];
    if (oasis_bits_is_finite(prev)) {
        const float prop = oasis_next_down(prev);
        if (prop > sc) sc = prop;
    }
    return sc;
}

inline bool oasis_topk_before(uint ua, int ba, uint ub, int bb) {
    if (ba < 0) return false;
    if (bb < 0) return true;
    return (ua > ub) || (ua == ub && ba < bb);
}

inline bool oasis_lrs_better(int a_rel, int a_empty, int a_lrs, int b_rel, int b_empty, int b_lrs) {
    if (a_rel < 0) return false;
    if (b_rel < 0) return true;
    if (a_empty != b_empty) return a_empty > b_empty;
    if (a_empty != 0) return a_rel < b_rel;
    if (a_lrs != b_lrs) return a_lrs < b_lrs;
    return a_rel < b_rel;
}

// In-place page-table bijection rebind for one KV head (keeps g2c[c2g[b]] == b).
inline void oasis_rebind(device int* g2c, device int* c2g, int W, int M, int slot, int new_blk) {
    if (slot < 0 || slot >= W) return;
    const int old_cpu = g2c[slot];
    if (old_cpu >= 0 && old_cpu < M && c2g[old_cpu] == slot) c2g[old_cpu] = -1;
    if (new_blk >= 0 && new_blk < M) {
        const int prev_slot = c2g[new_blk];
        if (prev_slot >= 0 && prev_slot < W && prev_slot != slot) g2c[prev_slot] = -1;
        c2g[new_blk] = slot;
    }
    g2c[slot] = new_blk;
}

inline float oasis_load_in(device const uchar* p, long idx, bool is_f32) {
    return is_f32 ? ((device const float*)p)[idx] : float(((device const half*)p)[idx]);
}

// ----------------------------------------------------------------------------
// 32-lane SIMD-group reductions (xor butterflies: every lane receives the result)
// ----------------------------------------------------------------------------
inline float oasis_simd_sum(float v) {
    for (ushort o = 16; o > 0; o >>= 1) v += simd_shuffle_xor(v, o);
    return v;
}

inline float oasis_simd_max(float v) {  // NaN ignored (plain compare), as CUDA INT8 paths
    for (ushort o = 16; o > 0; o >>= 1) {
        const float x = simd_shuffle_xor(v, o);
        if (x > v) v = x;
    }
    return v;
}

inline float oasis_simd_max_nan(float v) {  // NaN propagates, as CUDA warp_max_all_f32
    for (ushort o = 16; o > 0; o >>= 1) {
        const float x = simd_shuffle_xor(v, o);
        if (oasis_bits_is_nan(x) || x > v) v = x;
    }
    return v;
}

// ----------------------------------------------------------------------------
// Orthonormal Walsh-Hadamard transform across one SIMD-group (zero TG memory).
// Lane `l` holds v[2c + j] = element (c * 64 + 2 * l + j), c in [0, D/64).
// Power-of-2 D: full-D WHT scaled 1/sqrt(D). D in {192, 320}: 64-block diagonal (1/8).
// ----------------------------------------------------------------------------
inline float oasis_wht_inv_scale(int D) {
    return (D == 512) ? 0.04419417382415922f :
           (D == 256) ? 0.0625f :
           (D == 128) ? 0.08838834764831845f :
                        0.125f;
}

inline void oasis_wht_simd(thread float* v, int lane, int D) {
    const int C = D / 64;
    for (int c = 0; c < C; ++c) {
        const float x = v[2 * c];
        const float y = v[2 * c + 1];
        v[2 * c] = x + y;
        v[2 * c + 1] = x - y;
    }
    for (ushort m = 1; m < 32; m <<= 1) {
        const bool hi = (lane & int(m)) != 0;
        for (int i = 0; i < 2 * C; ++i) {
            const float x = v[i];
            const float o = simd_shuffle_xor(x, m);
            v[i] = hi ? (o - x) : (x + o);
        }
    }
    if ((C & (C - 1)) == 0) {
        for (int s = 1; s < C; s <<= 1) {
            for (int c = 0; c < C; ++c) {
                if ((c & s) != 0) continue;
                for (int r = 0; r < 2; ++r) {
                    const float x = v[2 * c + r];
                    const float y = v[2 * (c + s) + r];
                    v[2 * c + r] = x + y;
                    v[2 * (c + s) + r] = x - y;
                }
            }
        }
    }
    const float inv = oasis_wht_inv_scale(D);
    for (int i = 0; i < 2 * C; ++i) v[i] *= inv;
}

// Symmetric INT4 pack of a WHT-domain vector (lane layout as above) into dst[D/2].
inline float oasis_pack_int4_simd(thread float* v, device uchar* dst, int lane, int D) {
    const int C = D / 64;
    float local_max = 0.0f;
    for (int i = 0; i < 2 * C; ++i) {
        const float x = fabs(v[i]);
        if (oasis_bits_is_nan(x) || x > local_max) local_max = x;
    }
    const float max_abs = oasis_simd_max_nan(local_max);
    const float scale = fmax(max_abs / 7.0f, 1e-30f);
    for (int c = 0; c < C; ++c) {
        const float f0 = fmin(fmax(rint(v[2 * c] / scale), -7.0f), 7.0f);
        const float f1 = fmin(fmax(rint(v[2 * c + 1] / scale), -7.0f), 7.0f);
        const int q0 = int(f0);
        const int q1 = int(f1);
        dst[c * 32 + lane] = uchar(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
    }
    return scale;
}

// Per-token randomized WHT + symmetric INT4 quantization (one SIMD-group per token).
template <typename T>
inline void oasis_quant_vec_wht4(device const T* src, device const float* signs,
                                 device uchar* dst, device float* out_scale, int lane, int D) {
    const int C = D / 64;
    float v[16];
    for (int c = 0; c < C; ++c) {
        const int d0 = c * 64 + 2 * lane;
        v[2 * c] = float(src[d0]) * signs[d0];
        v[2 * c + 1] = float(src[d0 + 1]) * signs[d0 + 1];
    }
    oasis_wht_simd(v, lane, D);
    const float scale = oasis_pack_int4_simd(v, dst, lane, D);
    if (lane == 0) *out_scale = scale;
}

inline void oasis_dequant_vec_wht4(device const uchar* src, float scale, device const float* signs,
                                   device half* dst, int lane, int D) {
    const int C = D / 64;
    float v[16];
    for (int c = 0; c < C; ++c) {
        const uint b = uint(src[c * 32 + lane]);
        v[2 * c] = float(int(b & 0xFu) - 8) * scale;
        v[2 * c + 1] = float(int((b >> 4) & 0xFu) - 8) * scale;
    }
    oasis_wht_simd(v, lane, D);
    for (int c = 0; c < C; ++c) {
        const int d0 = c * 64 + 2 * lane;
        dst[d0] = half(v[2 * c] * signs[d0]);
        dst[d0 + 1] = half(v[2 * c + 1] * signs[d0 + 1]);
    }
}

// Per-token symmetric INT8 quantization of K and V (one SIMD-group per token).
template <typename T>
inline void oasis_quant_token_int8(device const T* tk, device const T* tv,
                                   device char* dk, device char* dv,
                                   device float* out_sk, device float* out_sv, int D, int lane) {
    float mk = 0.0f;
    float mv = 0.0f;
    for (int d = lane; d < D; d += 32) {
        const float fk = fabs(float(tk[d]));
        const float fv = fabs(float(tv[d]));
        if (fk > mk) mk = fk;
        if (fv > mv) mv = fv;
    }
    mk = oasis_simd_max(mk);
    mv = oasis_simd_max(mv);
    const float sk = fmax(mk / 127.0f, 1e-7f);
    const float sv = fmax(mv / 127.0f, 1e-7f);
    const float inv_sk = 1.0f / sk;
    const float inv_sv = 1.0f / sv;
    if (lane == 0) {
        *out_sk = sk;
        *out_sv = sv;
    }
    for (int d = lane; d < D; d += 32) {
        dk[d] = char(fmin(fmax(rint(float(tk[d]) * inv_sk), -127.0f), 127.0f));
        dv[d] = char(fmin(fmax(rint(float(tv[d]) * inv_sv), -127.0f), 127.0f));
    }
}

// Exact outward-rounding Quest INT8 scale factor: (1 + 2^-20) / 127 (0x3c01020c).
inline float oasis_quest_scale_factor() { return as_type<float>(0x3c01020cu); }

// Strict outward-rounding INT8 Quest seal (SIMD-group 0 -> min, SIMD-group 1 -> max)
// from threadgroup FP32 extrema. 1-ULP guard: q_min*s_min <= k_min, q_max*s_max >= k_max.
inline void oasis_seal_quest_int8(threadgroup const float* tmin, threadgroup const float* tmax,
                                  device char* kmin, device char* kmax,
                                  device float* smin, device float* smax,
                                  int D, int sg, int lane) {
    if (sg > 1) return;
    threadgroup const float* src = (sg == 0) ? tmin : tmax;
    float mx = 0.0f;
    for (int d = lane; d < D; d += 32) {
        const float x = fabs(src[d]);
        if (x > mx) mx = x;
    }
    mx = oasis_simd_max(mx);
    const float scale = fmax(mx * oasis_quest_scale_factor(), 1e-30f);
    if (sg == 0) {
        if (lane == 0) *smin = scale;
        for (int d = lane; d < D; d += 32) {
            const float x = src[d];
            float q = fmin(fmax(floor(x / scale), -127.0f), 127.0f);
            if (q * scale > x && q > -127.0f) q -= 1.0f;
            kmin[d] = char(q);
        }
    } else {
        if (lane == 0) *smax = scale;
        for (int d = lane; d < D; d += 32) {
            const float x = src[d];
            float q = fmin(fmax(ceil(x / scale), -127.0f), 127.0f);
            if (q * scale < x && q < 127.0f) q += 1.0f;
            kmax[d] = char(q);
        }
    }
}

// SphereIndex seal of one (B, D) key block (token stride `tok_stride`) by one SIMD-group:
// centroid -> (r_rope, r_nope) max-radii -> randomized WHT -> symmetric INT4 + FP32 scale.
template <typename T>
inline void oasis_seal_sphere(device const T* k_blk, long tok_stride, device const float* signs,
                              int B, int rope_dim, int D,
                              device uchar* dst_packed, device float* dst_scale, device half* dst_radii,
                              int lane) {
    const int C = D / 64;
    float mu[16];
    for (int i = 0; i < 2 * C; ++i) mu[i] = 0.0f;
    for (int t = 0; t < B; ++t) {
        device const T* row = k_blk + long(t) * tok_stride;
        for (int c = 0; c < C; ++c) {
            const int d0 = c * 64 + 2 * lane;
            mu[2 * c] += float(row[d0]);
            mu[2 * c + 1] += float(row[d0 + 1]);
        }
    }
    const float inv_b = 1.0f / float(B);
    for (int i = 0; i < 2 * C; ++i) mu[i] *= inv_b;

    float max_sq_rope = 0.0f;
    float max_sq_nope = 0.0f;
    if (B > 1) {
        for (int t = 0; t < B; ++t) {
            device const T* row = k_blk + long(t) * tok_stride;
            float sq_rope = 0.0f;
            float sq_nope = 0.0f;
            for (int c = 0; c < C; ++c) {
                const int d0 = c * 64 + 2 * lane;
                const float df0 = float(row[d0]) - mu[2 * c];
                const float df1 = float(row[d0 + 1]) - mu[2 * c + 1];
                if (d0 < rope_dim) sq_rope = fma(df0, df0, sq_rope); else sq_nope = fma(df0, df0, sq_nope);
                if (d0 + 1 < rope_dim) sq_rope = fma(df1, df1, sq_rope); else sq_nope = fma(df1, df1, sq_nope);
            }
            sq_rope = oasis_simd_sum(sq_rope);
            sq_nope = oasis_simd_sum(sq_nope);
            if (oasis_bits_is_nan(sq_rope) || sq_rope > max_sq_rope) max_sq_rope = sq_rope;
            if (oasis_bits_is_nan(sq_nope) || sq_nope > max_sq_nope) max_sq_nope = sq_nope;
        }
    }
    if (lane == 0) {
        dst_radii[0] = half(fmin(fmax(sqrt(max_sq_rope), 0.0f), 65504.0f));
        dst_radii[1] = half(fmin(fmax(sqrt(max_sq_nope), 0.0f), 65504.0f));
    }
    for (int c = 0; c < C; ++c) {
        const int d0 = c * 64 + 2 * lane;
        mu[2 * c] *= signs[d0];
        mu[2 * c + 1] *= signs[d0 + 1];
    }
    oasis_wht_simd(mu, lane, D);
    const float scale = oasis_pack_int4_simd(mu, dst_packed, lane, D);
    if (lane == 0) *dst_scale = scale;
}

// Per-head ring slot for local-only heads (2-group head-aware W_h).
inline int oasis_head_ring_slot(constant OasisKArgs& a, int h, int ring_slot, int prev_blk) {
    if (oasis_is_ret_head(a, h) || ring_slot < 0 || prev_blk < a.sink) return ring_slot;
    const int head_local = a.local_only;
    const int head_lstart = a.W - head_local;
    return (head_local > 1) ? (head_lstart + ((prev_blk - a.sink) % (head_local - 1))) : -1;
}

// ============================================================================
// 1. Decode append. Grid: ceil(H_kv*D/256). TG budget: 0 B.
//    flag0 = track Quest FP32 tail extrema (owner layer, Quest index).
// ============================================================================
kernel void oasis_append_decode(
    constant OasisKArgs& a     [[buffer(0)]],
    device half*  hot_k        [[buffer(1)]],
    device half*  hot_v        [[buffer(2)]],
    device float* tail_min     [[buffer(3)]],
    device float* tail_max     [[buffer(4)]],
    device int*   g2c_all      [[buffer(5)]],
    device int*   c2g_all      [[buffer(6)]],
    device int*   lrs_all      [[buffer(7)]],
    device const uchar* k_in   [[buffer(8)]],
    device const uchar* v_in   [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 ntg   [[threads_per_threadgroup]]) {
    const long idx = long(tgpig.x) * long(ntg.x) + long(tpitg.x);
    const long total = long(a.H_kv) * long(a.D);
    if (idx >= total) return;
    const int h = int(idx / a.D);
    const int d = int(idx - long(h) * a.D);
    const bool f32 = a.in_f32 != 0;
    const half kv = half(oasis_load_in(k_in, idx, f32));
    const half vv = half(oasis_load_in(v_in, idx, f32));
    const long dst = long(h) * a.head_stride + long(a.dst_slot) * a.slot_stride + long(a.off) * a.tok_stride + d;
    hot_k[dst] = kv;
    hot_v[dst] = vv;
    const bool track = a.flag0 != 0;
    if (a.off == 0) {
        if (track) {
            tail_min[idx] = float(kv);
            tail_max[idx] = float(kv);
        }
        if (d == 0) {
            oasis_rebind(g2c_all + long(h) * a.W, c2g_all + long(h) * a.M, a.W, a.M, a.dst_slot, a.blk);
            lrs_all[long(h) * a.W + a.dst_slot] = a.step;
        }
    } else if (track) {
        const float f = float(kv);
        tail_min[idx] = fmin(tail_min[idx], f);
        tail_max[idx] = fmax(tail_max[idx], f);
    }
}

// Shared-KV tail layer decode append: copy owner's freshly appended token.
kernel void oasis_append_decode_shared(
    constant OasisKArgs& a     [[buffer(0)]],
    device half*  hot_k        [[buffer(1)]],
    device half*  hot_v        [[buffer(2)]],
    device const half* src_k   [[buffer(3)]],
    device const half* src_v   [[buffer(4)]],
    device int*   g2c_all      [[buffer(5)]],
    device int*   c2g_all      [[buffer(6)]],
    device int*   lrs_all      [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 ntg   [[threads_per_threadgroup]]) {
    const long idx = long(tgpig.x) * long(ntg.x) + long(tpitg.x);
    const long total = long(a.H_kv) * long(a.D);
    if (idx >= total) return;
    const int h = int(idx / a.D);
    const int d = int(idx - long(h) * a.D);
    const long off = long(h) * a.head_stride + long(a.dst_slot) * a.slot_stride + long(a.off) * a.tok_stride + d;
    hot_k[off] = src_k[off];
    hot_v[off] = src_v[off];
    if (a.off == 0 && d == 0) {
        oasis_rebind(g2c_all + long(h) * a.W, c2g_all + long(h) * a.M, a.W, a.M, a.dst_slot, a.blk);
        lrs_all[long(h) * a.W + a.dst_slot] = a.step;
    }
}

// ============================================================================
// 2. Block-boundary flush. Grid: H_kv. TG budget: 2 * 2048 * 4 = 16384 B.
//    flag0 = 1: owner layer (cold flush + index seal); 0: shared layer (rotate/zero/rebind).
//    prev_slot/prev_blk: block to flush/seal; ring_slot/new_slot/new_blk = -1 disables.
// ============================================================================
kernel void oasis_flush_block(
    constant OasisKArgs& a        [[buffer(0)]],
    device half*  hot_k           [[buffer(1)]],
    device half*  hot_v           [[buffer(2)]],
    device uchar* cold_k          [[buffer(3)]],
    device uchar* cold_v          [[buffer(4)]],
    device float* cold_ks         [[buffer(5)]],
    device float* cold_vs         [[buffer(6)]],
    device int*   g2c_all         [[buffer(7)]],
    device int*   c2g_all         [[buffer(8)]],
    device int*   lrs_all         [[buffer(9)]],
    device const float* tail_min  [[buffer(10)]],
    device const float* tail_max  [[buffer(11)]],
    device char*  idx_kmin        [[buffer(12)]],
    device char*  idx_kmax        [[buffer(13)]],
    device float* idx_smin        [[buffer(14)]],
    device float* idx_smax        [[buffer(15)]],
    device const float* signs     [[buffer(16)]],
    device uchar* sph_packed      [[buffer(17)]],
    device float* sph_scale       [[buffer(18)]],
    device half*  sph_radii       [[buffer(19)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 ntg   [[threads_per_threadgroup]]) {
    OASIS_TG float s_min[OASIS_MAX_D];
    OASIS_TG float s_max[OASIS_MAX_D];
    (void)ntg;

    const int h = int(tgpig.x);
    if (h >= a.H_kv) return;
    const int tid = int(tpitg.x);
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const int D = a.D;
    const int B = a.B;
    const bool owner = a.flag0 != 0;
    const bool sphere = a.index_mode == 1;
    const bool wht4 = a.host_quant == 1;

    const int prev_slot = a.prev_slot;
    const int prev_blk = a.prev_blk;
    const int new_slot = a.new_slot;
    const int new_blk = a.new_blk;
    const int ring_slot = oasis_head_ring_slot(a, h, a.ring_slot, prev_blk);
    const long head_base = long(h) * a.head_stride;
    const long block_elems = long(B) * D;
    const bool have_prev = prev_slot >= 0 && prev_slot < a.W && prev_blk >= 0 && prev_blk < a.M;

    // Stage exact FP32 tail extrema for the Quest seal.
    if (owner && !sphere && have_prev) {
        for (int d = tid; d < D; d += OASIS_TPB) {
            s_min[d] = tail_min[long(h) * D + d];
            s_max[d] = tail_max[long(h) * D + d];
        }
        OASIS_TG_BARRIER();
    }

    // Step 1: flush prev_slot -> cold KV (every head, so truncate / OKVS1 stay lossless).
    if (owner && have_prev) {
        const long src_base = head_base + long(prev_slot) * a.slot_stride;
        const long dst_blk = long(h) * a.M + prev_blk;
        device float* sk = cold_ks + dst_blk * B;
        device float* sv = cold_vs + dst_blk * B;
        if (wht4) {
            const long blk_bytes = long(B) * (FC_D / 2);
            device uchar* dk = cold_k + dst_blk * blk_bytes;
            device uchar* dv = cold_v + dst_blk * blk_bytes;
            for (int t = sg; t < B; t += OASIS_NSG) {
                device const half* tk = hot_k + src_base + long(t) * a.tok_stride;
                device const half* tv = hot_v + src_base + long(t) * a.tok_stride;
                oasis_quant_vec_wht4(tk, signs, dk + long(t) * (FC_D / 2), sk + t, lane, FC_D);
                oasis_quant_vec_wht4(tv, signs, dv + long(t) * (FC_D / 2), sv + t, lane, FC_D);
            }
        } else {
            device char* dk = (device char*)cold_k + dst_blk * block_elems;
            device char* dv = (device char*)cold_v + dst_blk * block_elems;
            for (int t = sg; t < B; t += OASIS_NSG) {
                device const half* tk = hot_k + src_base + long(t) * a.tok_stride;
                device const half* tv = hot_v + src_base + long(t) * a.tok_stride;
                oasis_quant_token_int8(tk, tv, dk + long(t) * D, dv + long(t) * D, sk + t, sv + t, D, lane);
            }
        }
    }

    // Step 2: copy prev_slot -> ring_slot.
    if (ring_slot >= 0 && ring_slot < a.W && prev_slot >= 0 && prev_slot < a.W && ring_slot != prev_slot) {
        const long src_base = head_base + long(prev_slot) * a.slot_stride;
        const long dst_base = head_base + long(ring_slot) * a.slot_stride;
        for (long i = tid; i < block_elems; i += OASIS_TPB) {
            const long t = i / D;
            const long d = i - t * D;
            const long o = t * a.tok_stride + d;
            hot_k[dst_base + o] = hot_k[src_base + o];
            hot_v[dst_base + o] = hot_v[src_base + o];
        }
    }

    // Step 3: seal the completed block (reads hot prev_slot BEFORE it is zeroed).
    if (owner && have_prev) {
        const long blk_idx = long(h) * a.M + prev_blk;
        if (sphere) {
            if (sg == 0) {
                oasis_seal_sphere(hot_k + head_base + long(prev_slot) * a.slot_stride, long(a.tok_stride),
                                  signs, B, a.rope_dim, FC_D,
                                  sph_packed + blk_idx * (FC_D / 2), sph_scale + blk_idx, sph_radii + blk_idx * 2,
                                  lane);
            }
        } else {
            oasis_seal_quest_int8(s_min, s_max, idx_kmin + blk_idx * D, idx_kmax + blk_idx * D,
                                  idx_smin + blk_idx, idx_smax + blk_idx, D, sg, lane);
        }
    }

    OASIS_BARRIER();

    // Step 4: zero new_slot (often == prev_slot == tail slot).
    if (new_slot >= 0 && new_slot < a.W) {
        const long dst_base = head_base + long(new_slot) * a.slot_stride;
        for (long i = tid; i < block_elems; i += OASIS_TPB) {
            const long t = i / D;
            const long d = i - t * D;
            const long o = dst_base + t * a.tok_stride + d;
            hot_k[o] = half(0.0f);
            hot_v[o] = half(0.0f);
        }
    }

    // Step 5: page-table rebind (ring slot first, then new open slot).
    if (tid == 0) {
        device int* g2c = g2c_all + long(h) * a.W;
        device int* c2g = c2g_all + long(h) * a.M;
        device int* lrs = lrs_all + long(h) * a.W;
        if (ring_slot >= 0 && ring_slot < a.W && prev_blk >= 0 && prev_blk < a.M) {
            oasis_rebind(g2c, c2g, a.W, a.M, ring_slot, prev_blk);
            lrs[ring_slot] = a.step;
        }
        if (new_slot >= 0 && new_slot < a.W && new_blk >= 0 && new_blk < a.M) {
            oasis_rebind(g2c, c2g, a.W, a.M, new_slot, new_blk);
            lrs[new_slot] = a.step;
        }
    }
}

// ============================================================================
// 3. Shrunk-Box Quest INT8 scorer. Grid: (ceil(M/32), H_kv). TG budget: 16384 B.
//    score_b = max_g sum_d (q+_hi * kmax + q-_lo * kmin), c_hi/lo = (1 +/- alpha)/2.
// ============================================================================
kernel void oasis_quest_score(
    constant OasisKArgs& a       [[buffer(0)]],
    device const uchar* q        [[buffer(1)]],
    device const char* kmin_all  [[buffer(2)]],
    device const char* kmax_all  [[buffer(3)]],
    device const float* smin_all [[buffer(4)]],
    device const float* smax_all [[buffer(5)]],
    device float* scores         [[buffer(6)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 ntg   [[threads_per_threadgroup]]) {
    OASIS_TG float s_hi[OASIS_MAX_D];
    OASIS_TG float s_lo[OASIS_MAX_D];
    (void)ntg;

    const int kBlocksPerWarp = 4;
    const int kBlocksPerTg = OASIS_NSG * kBlocksPerWarp;
    const int h = int(tgpig.y);
    const int M = a.M;
    const int tile_start = int(tgpig.x) * kBlocksPerTg;
    if (h >= a.H_kv || tile_start >= M) return;
    const int tile_end = min(tile_start + kBlocksPerTg, M);
    const int tid = int(tpitg.x);
    device float* out_row = scores + long(h) * M;
    const int elig_start = a.elig_start;
    const int elig_end = a.elig_end;

    if (!oasis_is_ret_head(a, h) || tile_start >= elig_end || tile_end <= elig_start) {
        for (int b = tile_start + tid; b < tile_end; b += OASIS_TPB) out_row[b] = -INFINITY;
        return;
    }

    const int D = a.D;
    const int G = a.H_q / a.H_kv;
    const int g_chunk_max = clamp(OASIS_MAX_D / D, 1, 8);
    const float c_hi = 0.5f * (1.0f + a.quest_alpha);
    const float c_lo = 0.5f * (1.0f - a.quest_alpha);
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const bool q32 = a.q_f32 != 0;
    const bool mode_max = a.gqa_mode == 0;
    device const char* kmin_base = kmin_all + long(h) * M * D;
    device const char* kmax_base = kmax_all + long(h) * M * D;
    device const float* smin_base = smin_all + long(h) * M;
    device const float* smax_base = smax_all + long(h) * M;
    const long q_base = long(h) * G * D;

    float out_val[4];
    for (int it = 0; it < kBlocksPerWarp; ++it) out_val[it] = mode_max ? -INFINITY : 0.0f;

    for (int g0 = 0; g0 < G; g0 += g_chunk_max) {
        const int g_cnt = min(G - g0, g_chunk_max);
        const int q_elems = g_cnt * D;
        for (int i = tid; i < q_elems; i += OASIS_TPB) {
            const float qf = oasis_load_in(q, q_base + long(g0) * D + i, q32);
            const bool nan = oasis_bits_is_nan(qf);
            const float qp = nan ? qf : ((qf > 0.0f) ? qf : 0.0f);
            const float qn = nan ? qf : ((qf < 0.0f) ? qf : 0.0f);
            s_hi[i] = c_hi * qp + c_lo * qn;
            s_lo[i] = c_hi * qn + c_lo * qp;
        }
        OASIS_TG_BARRIER();

        for (int it = 0; it < kBlocksPerWarp; ++it) {
            const int b = tile_start + it * OASIS_NSG + sg;
            if (b < elig_start || b >= elig_end || b >= tile_end) continue;  // uniform per SIMD-group
            device const char* kmn = kmin_base + long(b) * D;
            device const char* kmx = kmax_base + long(b) * D;
            const float s_min = smin_base[b];
            const float s_max = smax_base[b];
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int d = lane; d < D; d += 32) {
                const float fn = float(kmn[d]) * s_min;
                const float fx = float(kmx[d]) * s_max;
                for (int g = 0; g < 8; ++g) {
                    if (g < g_cnt) acc[g] = fma(s_lo[g * D + d], fn, fma(s_hi[g * D + d], fx, acc[g]));
                }
            }
            for (int g = 0; g < 8; ++g) {
                if (g >= g_cnt) break;
                const float val = oasis_simd_sum(acc[g]);
                if (mode_max) {
                    if ((g0 == 0 && g == 0) || oasis_bits_is_nan(val) || val > out_val[it]) out_val[it] = val;
                } else {
                    out_val[it] += val;
                }
            }
        }
        if (g0 + g_chunk_max < G) OASIS_TG_BARRIER();
    }

    if (lane == 0) {
        const float inv_g = 1.0f / float(G);
        for (int it = 0; it < kBlocksPerWarp; ++it) {
            const int b = tile_start + it * OASIS_NSG + sg;
            if (b >= tile_end) continue;
            if (b < elig_start || b >= elig_end) out_row[b] = -INFINITY;
            else out_row[b] = mode_max ? out_val[it] : out_val[it] * inv_g;
        }
    }
}

// ============================================================================
// 4. SphereIndex INT4 WHT scorer. Grid: (ceil(M/64), H_kv). TG budget: 4096*4 + 2*64*4 = 16896 B.
//    score_b = scale_b * <WHT(signs*q), int4_b> + beta * (|q_rope| r_rope + |q_nope| r_nope)
// ============================================================================
kernel void oasis_sphere_score(
    constant OasisKArgs& a        [[buffer(0)]],
    device const uchar* q         [[buffer(1)]],
    device const uchar* packed    [[buffer(2)]],
    device const float* scale_all [[buffer(3)]],
    device const half*  radii_all [[buffer(4)]],
    device const float* signs     [[buffer(5)]],
    device float* scores          [[buffer(6)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 ntg   [[threads_per_threadgroup]]) {
    OASIS_TG float s_q[4096];
    OASIS_TG float s_qn_rope[64];
    OASIS_TG float s_qn_nope[64];
    (void)ntg;

    const int kBlocksPerSg = 8;
    const int kBlocksPerTg = OASIS_NSG * kBlocksPerSg;
    const int h = int(tgpig.y);
    const int M = a.M;
    const int tile_start = int(tgpig.x) * kBlocksPerTg;
    if (h >= a.H_kv || tile_start >= M) return;
    const int tile_end = min(tile_start + kBlocksPerTg, M);
    const int tid = int(tpitg.x);
    device float* out_row = scores + long(h) * M;
    const int elig_start = a.elig_start;
    const int elig_end = a.elig_end;

    if (!oasis_is_ret_head(a, h) || tile_start >= elig_end || tile_end <= elig_start) {
        for (int b = tile_start + tid; b < tile_end; b += OASIS_TPB) out_row[b] = -INFINITY;
        return;
    }

    const int D = FC_D;
    const int C = D / 64;
    const int q_tile = min(64, 4096 / D);
    const int G = a.H_q / a.H_kv;
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const bool q32 = a.q_f32 != 0;
    const bool mode_max = a.gqa_mode == 0;
    const float beta = a.sphere_beta;
    const bool use_beta = beta != 0.0f;
    const int rope_dim = a.rope_dim;

    float best[8];
    for (int i = 0; i < kBlocksPerSg; ++i) best[i] = mode_max ? -INFINITY : 0.0f;

    for (int q0 = 0; q0 < G; q0 += q_tile) {
        const int q_n = min(G - q0, q_tile);
        // Stage 1: SIMD-groups transform q vectors in registers -> threadgroup memory.
        for (int ql = sg; ql < q_n; ql += OASIS_NSG) {
            const long q_off = long(h * G + q0 + ql) * D;
            float v[16];
            float sq_rope = 0.0f;
            float sq_nope = 0.0f;
            for (int c = 0; c < C; ++c) {
                const int d0 = c * 64 + 2 * lane;
                const float x0 = oasis_load_in(q, q_off + d0, q32);
                const float x1 = oasis_load_in(q, q_off + d0 + 1, q32);
                if (d0 < rope_dim) sq_rope = fma(x0, x0, sq_rope); else sq_nope = fma(x0, x0, sq_nope);
                if (d0 + 1 < rope_dim) sq_rope = fma(x1, x1, sq_rope); else sq_nope = fma(x1, x1, sq_nope);
                v[2 * c] = x0 * signs[d0];
                v[2 * c + 1] = x1 * signs[d0 + 1];
            }
            sq_rope = oasis_simd_sum(sq_rope);
            sq_nope = oasis_simd_sum(sq_nope);
            if (lane == 0) {
                s_qn_rope[ql] = sqrt(sq_rope);
                s_qn_nope[ql] = sqrt(sq_nope);
            }
            oasis_wht_simd(v, lane, D);
            for (int c = 0; c < C; ++c) {
                s_q[ql * D + c * 64 + 2 * lane] = v[2 * c];
                s_q[ql * D + c * 64 + 2 * lane + 1] = v[2 * c + 1];
            }
        }
        OASIS_TG_BARRIER();

        // Stage 2: each SIMD-group scores 8 blocks; lane l owns packed bytes l, l+32, ...
        for (int i = 0; i < kBlocksPerSg; ++i) {
            const int b = tile_start + sg * kBlocksPerSg + i;
            if (b >= tile_end || b < elig_start || b >= elig_end) continue;  // uniform per SIMD-group
            device const uchar* p_blk = packed + (long(h) * M + b) * (D / 2);
            float e[16];
            for (int c = 0; c < C; ++c) {
                const uint byte = uint(p_blk[c * 32 + lane]);
                e[2 * c] = float(int(byte & 0xFu) - 8);
                e[2 * c + 1] = float(int((byte >> 4) & 0xFu) - 8);
            }
            const float sc = scale_all[long(h) * M + b];
            float r_rope = 0.0f;
            float r_nope = 0.0f;
            if (use_beta) {
                r_rope = float(radii_all[(long(h) * M + b) * 2]);
                r_nope = float(radii_all[(long(h) * M + b) * 2 + 1]);
            }
            float cur = best[i];
            for (int ql = 0; ql < q_n; ++ql) {
                float acc = 0.0f;
                for (int c = 0; c < C; ++c) {
                    const int k2 = 2 * (c * 32 + lane);
                    acc = fma(s_q[ql * D + k2], e[2 * c], acc);
                    acc = fma(s_q[ql * D + k2 + 1], e[2 * c + 1], acc);
                }
                acc = oasis_simd_sum(acc);
                float score = acc * sc;
                if (use_beta) score = fma(beta, fma(s_qn_rope[ql], r_rope, s_qn_nope[ql] * r_nope), score);
                if (mode_max) {
                    if ((q0 == 0 && ql == 0) || oasis_bits_is_nan(score) || score > cur) cur = score;
                } else {
                    cur += score;
                }
            }
            best[i] = cur;
        }
        if (q0 + q_tile < G) OASIS_TG_BARRIER();
    }

    if (lane == 0) {
        const float inv_g = 1.0f / float(G);
        for (int i = 0; i < kBlocksPerSg; ++i) {
            const int b = tile_start + sg * kBlocksPerSg + i;
            if (b >= tile_end) continue;
            if (b < elig_start || b >= elig_end) out_row[b] = -INFINITY;
            else out_row[b] = mode_max ? best[i] : best[i] * inv_g;
        }
    }
}

// ============================================================================
// 5. Fused radix Top-K + bitonic sort + delta select + capped LRS eviction + rebind.
//    Grid: H_kv. TG budget: 5 * 1024 * 4 (top_u, top_blk, top_slot, sparse_g2c, sparse_lrs)
//    + 256 * 4 (hist) + 32 * 4 (prot) + 64 * 4 (misses) + 352 B scalars = 22112 B.
// ============================================================================
kernel void oasis_topk_select(
    constant OasisKArgs& a        [[buffer(0)]],
    device const float* scores    [[buffer(1)]],
    device int*   g2c_all         [[buffer(2)]],
    device int*   c2g_all         [[buffer(3)]],
    device int*   lrs_all         [[buffer(4)]],
    device int*   src_blocks      [[buffer(5)]],
    device int*   dst_slots       [[buffer(6)]],
    device uchar* admit_valid     [[buffer(7)]],
    device int*   topk_out        [[buffer(8)]],
    device atomic_uint* admitted  [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 ntg   [[threads_per_threadgroup]]) {
    OASIS_TG uint s_top_u[OASIS_MAX_SPARSE];
    OASIS_TG int  s_top_blk[OASIS_MAX_SPARSE];
    OASIS_TG int  s_top_slot[OASIS_MAX_SPARSE];
    OASIS_TG int  s_sparse_g2c[OASIS_MAX_SPARSE];
    OASIS_TG int  s_sparse_lrs[OASIS_MAX_SPARSE];
    OASIS_TG atomic_uint s_hist[256];
    OASIS_TG atomic_uint s_prot[OASIS_MAX_SPARSE / 32];
    OASIS_TG int  s_misses[OASIS_MAX_CAP];
    OASIS_TG int  s_red_rel[OASIS_NSG];
    OASIS_TG int  s_red_empty[OASIS_NSG];
    OASIS_TG int  s_red_lrs[OASIS_NSG];
    OASIS_TG int  s_warp_gt[OASIS_NSG];
    OASIS_TG int  s_warp_eq[OASIS_NSG];
    OASIS_TG uint s_scalars[8];  // 0 prefix, 1 mask, 2 remaining, 3 n_greater, 4 total_valid
    OASIS_TG int  s_ints[8];     // 0 gt_off, 1 eq_off, 2 chunk_gt_base, 3 chunk_eq_base, 4 n_miss, 5 best_rel
    (void)ntg;

    const int h = int(tgpig.x);
    if (h >= a.H_kv) return;
    const int tid = int(tpitg.x);
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const int M = a.M;
    const int W = a.W;
    const int sink = a.sink;
    const int lstart = a.lstart;
    const int C = a.cap;
    const int step = a.step;
    const int elig_start = a.elig_start;
    const int elig_end = a.elig_end;
    const int s_cnt = lstart - sink;
    const bool cofetch = a.cofetch != 0;

    for (int j = tid; j < C; j += OASIS_TPB) {
        src_blocks[h * C + j] = -1;
        dst_slots[h * C + j] = -1;
        admit_valid[h * C + j] = uchar(0);
    }
    for (int j = tid; j < s_cnt; j += OASIS_TPB) topk_out[h * s_cnt + j] = -1;
    OASIS_BARRIER();

    if (!oasis_is_ret_head(a, h)) return;
    const int n_elig = elig_end - elig_start;
    if (n_elig <= 0 || s_cnt <= 0) return;
    const int K_req = min(min(s_cnt, n_elig), OASIS_MAX_SPARSE);
    device const float* row = scores + long(h) * M;

    // Pass 0: histogram of bits 24..31 over valid scores.
    atomic_store_explicit(&s_hist[tid], 0u, memory_order_relaxed);
    OASIS_TG_BARRIER();
    for (int b = elig_start + tid; b < elig_end; b += OASIS_TPB) {
        const float sc = oasis_effective_score(row, b, elig_start, cofetch);
        if (oasis_valid_score(sc)) atomic_fetch_add_explicit(&s_hist[oasis_ordered_u32(sc) >> 24], 1u, memory_order_relaxed);
    }
    OASIS_TG_BARRIER();
    if (tid == 0) {
        uint tot = 0u;
        for (int bin = 255; bin >= 0; --bin) tot += atomic_load_explicit(&s_hist[bin], memory_order_relaxed);
        s_scalars[4] = tot;
        s_scalars[0] = 0u;
        s_scalars[1] = 0u;
        s_scalars[3] = 0u;
        s_scalars[2] = uint(K_req);
        if (tot > uint(K_req)) {
            uint acc = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                const uint cnt = atomic_load_explicit(&s_hist[bin], memory_order_relaxed);
                if (acc + cnt >= uint(K_req)) {
                    s_scalars[3] = acc;
                    s_scalars[2] = uint(K_req) - acc;
                    s_scalars[0] = uint(bin) << 24;
                    s_scalars[1] = 0xff000000u;
                    break;
                }
                acc += cnt;
            }
        }
    }
    OASIS_TG_BARRIER();
    const uint total_valid = s_scalars[4];
    if (total_valid == 0u) return;

    const uint lane_mask = (1u << uint(lane)) - 1u;
    int K_eff = 0;
    if (total_valid <= uint(K_req)) {
        // Collect all valid entries in ascending block order (SIMD ballot compaction).
        K_eff = int(total_valid);
        if (tid == 0) s_ints[0] = 0;
        OASIS_TG_BARRIER();
        for (int base = elig_start; base < elig_end; base += OASIS_TPB) {
            const int b = base + tid;
            bool valid = false;
            uint u = 0u;
            if (b < elig_end) {
                const float sc = oasis_effective_score(row, b, elig_start, cofetch);
                if (oasis_valid_score(sc)) {
                    valid = true;
                    u = oasis_ordered_u32(sc);
                }
            }
            const uint wmask = uint((ulong)((simd_vote::vote_t)simd_ballot(valid)));
            const int intra = int(popcount(wmask & lane_mask));
            if (lane == 0) s_warp_gt[sg] = int(popcount(wmask));
            OASIS_TG_BARRIER();
            if (tid == 0) {
                int sum = 0;
                for (int w = 0; w < OASIS_NSG; ++w) {
                    const int c = s_warp_gt[w];
                    s_warp_gt[w] = sum;
                    sum += c;
                }
                s_ints[2] = s_ints[0];
                s_ints[0] += sum;
            }
            OASIS_TG_BARRIER();
            if (valid) {
                const int dst = s_ints[2] + s_warp_gt[sg] + intra;
                if (dst < K_eff) {
                    s_top_u[dst] = u;
                    s_top_blk[dst] = b;
                }
            }
            OASIS_TG_BARRIER();
        }
    } else {
        // Radix passes 1..3 (bits 16..23, 8..15, 0..7).
        K_eff = K_req;
        for (int pass = 1; pass < 4; ++pass) {
            const uint shift = uint(24 - pass * 8);
            atomic_store_explicit(&s_hist[tid], 0u, memory_order_relaxed);
            OASIS_TG_BARRIER();
            const uint cur_mask = s_scalars[1];
            const uint cur_prefix = s_scalars[0];
            for (int b = elig_start + tid; b < elig_end; b += OASIS_TPB) {
                const float sc = oasis_effective_score(row, b, elig_start, cofetch);
                if (oasis_valid_score(sc)) {
                    const uint u = oasis_ordered_u32(sc);
                    if ((u & cur_mask) == cur_prefix) {
                        atomic_fetch_add_explicit(&s_hist[(u >> shift) & 0xffu], 1u, memory_order_relaxed);
                    }
                }
            }
            OASIS_TG_BARRIER();
            if (tid == 0) {
                uint acc = 0u;
                const uint rem = s_scalars[2];
                for (int bin = 255; bin >= 0; --bin) {
                    const uint cnt = atomic_load_explicit(&s_hist[bin], memory_order_relaxed);
                    if (acc + cnt >= rem) {
                        s_scalars[3] += acc;
                        s_scalars[2] = rem - acc;
                        s_scalars[0] |= (uint(bin) << shift);
                        s_scalars[1] |= (0xffu << shift);
                        break;
                    }
                    acc += cnt;
                }
            }
            OASIS_TG_BARRIER();
        }

        const uint thresh = s_scalars[0];
        const int n_gt = int(s_scalars[3]);
        const int n_eq_need = K_eff - n_gt;
        if (tid == 0) {
            s_ints[0] = 0;
            s_ints[1] = 0;
        }
        OASIS_TG_BARRIER();
        for (int base = elig_start; base < elig_end; base += OASIS_TPB) {
            const int b = base + tid;
            bool is_gt = false;
            bool is_eq = false;
            uint u = 0u;
            if (b < elig_end) {
                const float sc = oasis_effective_score(row, b, elig_start, cofetch);
                if (oasis_valid_score(sc)) {
                    u = oasis_ordered_u32(sc);
                    is_gt = u > thresh;
                    is_eq = u == thresh;
                }
            }
            const uint m_gt = uint((ulong)((simd_vote::vote_t)simd_ballot(is_gt)));
            const uint m_eq = uint((ulong)((simd_vote::vote_t)simd_ballot(is_eq)));
            const int intra_gt = int(popcount(m_gt & lane_mask));
            const int intra_eq = int(popcount(m_eq & lane_mask));
            if (lane == 0) {
                s_warp_gt[sg] = int(popcount(m_gt));
                s_warp_eq[sg] = int(popcount(m_eq));
            }
            OASIS_TG_BARRIER();
            if (tid == 0) {
                int sum_gt = 0;
                int sum_eq = 0;
                for (int w = 0; w < OASIS_NSG; ++w) {
                    const int cg = s_warp_gt[w];
                    const int ce = s_warp_eq[w];
                    s_warp_gt[w] = sum_gt;
                    s_warp_eq[w] = sum_eq;
                    sum_gt += cg;
                    sum_eq += ce;
                }
                s_ints[2] = s_ints[0];
                s_ints[0] += sum_gt;
                s_ints[3] = s_ints[1];
                s_ints[1] += sum_eq;
            }
            OASIS_TG_BARRIER();
            if (is_gt) {
                const int dst = s_ints[2] + s_warp_gt[sg] + intra_gt;
                if (dst < n_gt) {
                    s_top_u[dst] = u;
                    s_top_blk[dst] = b;
                }
            }
            if (is_eq) {
                const int eq_idx = s_ints[3] + s_warp_eq[sg] + intra_eq;
                if (eq_idx < n_eq_need) {
                    s_top_u[n_gt + eq_idx] = u;
                    s_top_blk[n_gt + eq_idx] = b;
                }
            }
            OASIS_TG_BARRIER();
        }
    }

    // Bitonic sort [0, P): descending score, ascending block index on ties.
    int P = 1;
    while (P < K_eff) P <<= 1;
    for (int i = K_eff + tid; i < P; i += OASIS_TPB) {
        s_top_u[i] = 0u;
        s_top_blk[i] = -1;
    }
    OASIS_TG_BARRIER();
    for (int k = 2; k <= P; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < P; i += OASIS_TPB) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = (i & k) == 0;
                    const uint ua = s_top_u[i];
                    const int ba = s_top_blk[i];
                    const uint ub = s_top_u[ixj];
                    const int bb = s_top_blk[ixj];
                    const bool swap = asc ? oasis_topk_before(ub, bb, ua, ba) : oasis_topk_before(ua, ba, ub, bb);
                    if (swap) {
                        s_top_u[i] = ub;
                        s_top_blk[i] = bb;
                        s_top_u[ixj] = ua;
                        s_top_blk[ixj] = ba;
                    }
                }
            }
            OASIS_TG_BARRIER();
        }
    }
    for (int i = tid; i < K_eff; i += OASIS_TPB) topk_out[h * s_cnt + i] = s_top_blk[i];

    device int* g2c = g2c_all + long(h) * W;
    device int* c2g = c2g_all + long(h) * M;
    device int* lrs_row = lrs_all + long(h) * W;
    for (int rel = tid; rel < s_cnt; rel += OASIS_TPB) {
        s_sparse_g2c[rel] = g2c[sink + rel];
        s_sparse_lrs[rel] = lrs_row[sink + rel];
    }
    const int n_words = min((s_cnt + 31) >> 5, OASIS_MAX_SPARSE / 32);
    if (tid < n_words) atomic_store_explicit(&s_prot[tid], 0u, memory_order_relaxed);
    OASIS_BARRIER();

    // 1) Hit protection + LRS refresh (distinct blocks map to distinct slots).
    for (int i = tid; i < K_eff; i += OASIS_TPB) {
        const int blk = s_top_blk[i];
        const int slot = (blk >= 0 && blk < M) ? c2g[blk] : INT_MIN;
        s_top_slot[i] = slot;
        if (slot >= sink && slot < lstart) {
            const int rel = slot - sink;
            if (rel < OASIS_MAX_SPARSE) {
                atomic_fetch_or_explicit(&s_prot[rel >> 5], 1u << uint(rel & 31), memory_order_relaxed);
                s_sparse_lrs[rel] = step;
            }
        }
    }
    OASIS_TG_BARRIER();

    // Misses in descending Top-K order, capped at C.
    if (tid == 0) {
        const int max_c = min(C, OASIS_MAX_CAP);
        int n_miss = 0;
        for (int i = 0; i < K_eff && n_miss < max_c; ++i) {
            const int slot = s_top_slot[i];
            if (slot < 0 && slot != INT_MIN) s_misses[n_miss++] = s_top_blk[i];
        }
        s_ints[4] = n_miss;
    }
    OASIS_TG_BARRIER();

    // 2) Per miss: parallel argmin over unprotected sparse slots (empty first, then oldest LRS).
    const int n_miss_total = s_ints[4];
    uint admitted_local = 0u;
    for (int j = 0; j < n_miss_total; ++j) {
        int my_rel = -1;
        int my_empty = 0;
        int my_lrs = INT_MAX;
        for (int rel = tid; rel < s_cnt; rel += OASIS_TPB) {
            const uint pw = atomic_load_explicit(&s_prot[rel >> 5], memory_order_relaxed);
            if ((pw & (1u << uint(rel & 31))) != 0u) continue;
            const int cur_cpu = s_sparse_g2c[rel];
            const int cand_empty = (cur_cpu < 0) ? 1 : 0;
            const int cand_lrs = (cand_empty != 0) ? 0 : s_sparse_lrs[rel];
            if (oasis_lrs_better(rel, cand_empty, cand_lrs, my_rel, my_empty, my_lrs)) {
                my_rel = rel;
                my_empty = cand_empty;
                my_lrs = cand_lrs;
            }
        }
        for (ushort o = 16; o > 0; o >>= 1) {
            const int o_rel = simd_shuffle_xor(my_rel, o);
            const int o_empty = simd_shuffle_xor(my_empty, o);
            const int o_lrs = simd_shuffle_xor(my_lrs, o);
            if (oasis_lrs_better(o_rel, o_empty, o_lrs, my_rel, my_empty, my_lrs)) {
                my_rel = o_rel;
                my_empty = o_empty;
                my_lrs = o_lrs;
            }
        }
        if (lane == 0) {
            s_red_rel[sg] = my_rel;
            s_red_empty[sg] = my_empty;
            s_red_lrs[sg] = my_lrs;
        }
        OASIS_TG_BARRIER();
        if (tid == 0) {
            int best_rel = -1;
            int best_empty = 0;
            int best_lrs = INT_MAX;
            for (int w = 0; w < OASIS_NSG; ++w) {
                if (oasis_lrs_better(s_red_rel[w], s_red_empty[w], s_red_lrs[w], best_rel, best_empty, best_lrs)) {
                    best_rel = s_red_rel[w];
                    best_empty = s_red_empty[w];
                    best_lrs = s_red_lrs[w];
                }
            }
            s_ints[5] = best_rel;
            if (best_rel >= 0) {
                atomic_fetch_or_explicit(&s_prot[best_rel >> 5], 1u << uint(best_rel & 31), memory_order_relaxed);
                const int old_cpu = s_sparse_g2c[best_rel];
                if (old_cpu >= 0 && old_cpu < M) c2g[old_cpu] = -1;
                const int new_cpu = s_misses[j];
                s_sparse_g2c[best_rel] = new_cpu;
                c2g[new_cpu] = sink + best_rel;
                s_sparse_lrs[best_rel] = step;
                src_blocks[h * C + j] = new_cpu;
                dst_slots[h * C + j] = sink + best_rel;
                admit_valid[h * C + j] = uchar(1);
                admitted_local += 1u;
            }
        }
        OASIS_TG_BARRIER();
        if (s_ints[5] < 0) break;
    }

    if (tid == 0 && admitted_local > 0u) {
        atomic_fetch_add_explicit(admitted, admitted_local, memory_order_relaxed);
    }
    OASIS_BARRIER();
    for (int rel = tid; rel < s_cnt; rel += OASIS_TPB) {
        g2c[sink + rel] = s_sparse_g2c[rel];
        lrs_row[sink + rel] = s_sparse_lrs[rel];
    }
}

// ============================================================================
// 6. Direct unified-memory cold -> hot gather (INT8 or WHT-INT4).
//    Grid: H_kv * C. TG budget: 0 B. Reads straight from MTLStorageModeShared cold KV.
// ============================================================================
kernel void oasis_gather(
    constant OasisKArgs& a        [[buffer(0)]],
    device const uchar* cold_k    [[buffer(1)]],
    device const uchar* cold_v    [[buffer(2)]],
    device const float* cold_ks   [[buffer(3)]],
    device const float* cold_vs   [[buffer(4)]],
    device const float* signs     [[buffer(5)]],
    device half* hot_k            [[buffer(6)]],
    device half* hot_v            [[buffer(7)]],
    device const int* src_blocks  [[buffer(8)]],
    device const int* dst_slots   [[buffer(9)]],
    device const uchar* admit     [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 ntg   [[threads_per_threadgroup]]) {
    (void)ntg;
    const int task = int(tgpig.x);
    if (task >= a.H_kv * a.cap || admit[task] == 0) return;
    const int h = task / a.cap;
    const int src_b = src_blocks[task];
    const int dst_s = dst_slots[task];
    if (src_b < 0 || src_b >= a.M || dst_s < 0 || dst_s >= a.W) return;
    const int tid = int(tpitg.x);
    const int B = a.B;
    const int D = a.D;
    const long src_blk = long(h) * a.M + src_b;
    device const float* sk = cold_ks + src_blk * B;
    device const float* sv = cold_vs + src_blk * B;
    const long dst_base = long(h) * a.head_stride + long(dst_s) * a.slot_stride;
    if (a.host_quant == 1) {
        const int sg = tid >> 5;
        const int lane = tid & 31;
        const long blk_bytes = long(B) * (FC_D / 2);
        device const uchar* bk = cold_k + src_blk * blk_bytes;
        device const uchar* bv = cold_v + src_blk * blk_bytes;
        for (int t = sg; t < B; t += OASIS_NSG) {
            oasis_dequant_vec_wht4(bk + long(t) * (FC_D / 2), sk[t], signs, hot_k + dst_base + long(t) * a.tok_stride, lane, FC_D);
            oasis_dequant_vec_wht4(bv + long(t) * (FC_D / 2), sv[t], signs, hot_v + dst_base + long(t) * a.tok_stride, lane, FC_D);
        }
    } else {
        const long block_elems = long(B) * D;
        device const char* bk = (device const char*)cold_k + src_blk * block_elems;
        device const char* bv = (device const char*)cold_v + src_blk * block_elems;
        for (long i = tid; i < block_elems; i += OASIS_TPB) {
            const long t = i / D;
            const long d = i - t * D;
            const long o = dst_base + t * a.tok_stride + d;
            hot_k[o] = half(float(bk[i]) * sk[t]);
            hot_v[o] = half(float(bv[i]) * sv[t]);
        }
    }
}

// ============================================================================
// 7. GQA FP16 mask: grid mask_heads. Shared (mask_heads == 1) reads KV head 0;
//    per-head (mask_heads == H_q) expands KV head iq / G. TG budget: 0 B.
// ============================================================================
kernel void oasis_build_mask(
    constant OasisKArgs& a       [[buffer(0)]],
    device const int* g2c_all    [[buffer(1)]],
    device half* mask            [[buffer(2)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 ntg   [[threads_per_threadgroup]]) {
    (void)ntg;
    const int iq = int(tgpig.x);
    if (iq >= a.mask_heads) return;
    const int G = a.H_q / a.H_kv;
    const int h_kv = (a.mask_heads > 1) ? (iq / G) : 0;
    const int B = a.B;
    const int kv_len = a.W * B;
    const int seq_len = a.seq_len;
    const int open_blk = (seq_len > 0) ? ((seq_len - 1) / B) : -1;
    const int open_valid = (seq_len > 0) ? (seq_len - open_blk * B) : 0;
    device const int* g2c = g2c_all + long(h_kv) * a.W;
    device half* out = mask + long(iq) * a.mask_n_q_pad * kv_len;
    for (int i = int(tpitg.x); i < kv_len; i += OASIS_TPB) {
        const int slot = i / B;
        const int off = i - slot * B;
        const int blk = g2c[slot];
        const bool valid = (blk >= 0) && ((blk != open_blk) || (off < open_valid));
        const half val = valid ? half(0.0f) : half(-INFINITY);
        for (int r = 0; r < a.mask_n_q_pad; ++r) out[long(r) * kv_len + i] = val;
    }
}

// 8. hot_rel_pos table (Inkling 2). Grid: 1. TG budget: 0 B.
kernel void oasis_build_rel_pos(
    constant OasisKArgs& a       [[buffer(0)]],
    device const int* g2c_all    [[buffer(1)]],
    device int* rel_pos          [[buffer(2)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 ntg   [[threads_per_threadgroup]]) {
    (void)ntg;
    (void)tgpig;
    const int B = a.B;
    const int kv_len = a.W * B;
    const int seq_len = a.seq_len;
    const int ext = a.n_rel_extent;
    const int q_pos = seq_len - 1;
    const int open_blk = (seq_len > 0) ? ((seq_len - 1) / B) : -1;
    const int open_valid = (seq_len > 0) ? (seq_len - open_blk * B) : 0;
    for (int i = int(tpitg.x); i < kv_len; i += OASIS_TPB) {
        if (seq_len <= 0) { rel_pos[i] = ext; continue; }
        const int slot = i / B;
        const int off = i - slot * B;
        if (slot >= a.sink && slot < a.lstart) { rel_pos[i] = ext; continue; }
        const int blk = g2c_all[slot];
        if (blk < 0 || (blk == open_blk && off >= open_valid)) { rel_pos[i] = ext; continue; }
        const int dist = q_pos - (blk * B + off);
        rel_pos[i] = (dist >= 0 && dist < ext) ? dist : ext;
    }
}

// ============================================================================
// 9. Prefill partial block -> hot slab (+ tail extrema). Grid: ceil(H_kv*D/256). TG: 0 B.
// ============================================================================
kernel void oasis_append_partial(
    constant OasisKArgs& a     [[buffer(0)]],
    device half*  hot_k        [[buffer(1)]],
    device half*  hot_v        [[buffer(2)]],
    device float* tail_min     [[buffer(3)]],
    device float* tail_max     [[buffer(4)]],
    device int*   g2c_all      [[buffer(5)]],
    device int*   c2g_all      [[buffer(6)]],
    device int*   lrs_all      [[buffer(7)]],
    device const uchar* k_in   [[buffer(8)]],
    device const uchar* v_in   [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 ntg   [[threads_per_threadgroup]]) {
    const long idx = long(tgpig.x) * long(ntg.x) + long(tpitg.x);
    const long total = long(a.H_kv) * long(a.D);
    if (idx >= total) return;
    const int h = int(idx / a.D);
    const int d = int(idx - long(h) * a.D);
    const bool f32 = a.in_f32 != 0;
    const bool track = a.flag0 != 0;
    const long dst_base = long(h) * a.head_stride + long(a.dst_slot) * a.slot_stride + d;
    const long in_base = long(h) * a.in_head_stride + d;
    float mn = (track && a.off_start > 0) ? tail_min[idx] : INFINITY;
    float mx = (track && a.off_start > 0) ? tail_max[idx] : -INFINITY;
    for (int i = 0; i < a.count; ++i) {
        const long src = in_base + long(a.in_tok_start + i) * a.in_tok_stride;
        const half kv = half(oasis_load_in(k_in, src, f32));
        const half vv = half(oasis_load_in(v_in, src, f32));
        const long dst = dst_base + long(a.off_start + i) * a.tok_stride;
        hot_k[dst] = kv;
        hot_v[dst] = vv;
        const float fk = float(kv);
        if (fk < mn) mn = fk;
        if (fk > mx) mx = fk;
    }
    if (track) {
        tail_min[idx] = mn;
        tail_max[idx] = mx;
    }
    if (a.zero_tail != 0) {
        for (int t = a.off_start + a.count; t < a.B; ++t) {
            const long dst = dst_base + long(t) * a.tok_stride;
            hot_k[dst] = half(0.0f);
            hot_v[dst] = half(0.0f);
        }
    }
    if (d == 0 && a.off_start == 0) {
        oasis_rebind(g2c_all + long(h) * a.W, c2g_all + long(h) * a.M, a.W, a.M, a.dst_slot, a.blk);
        lrs_all[long(h) * a.W + a.dst_slot] = a.step;
    }
}

// ============================================================================
// 10. Prefill full blocks -> cold KV (INT8 / WHT-INT4) + index seal (Quest / Sphere).
//     Grid: (n_full, H_kv). TG budget: 2 * 2048 * 4 = 16384 B.
// ============================================================================
template <typename T>
inline void oasis_prefill_full_impl(constant OasisKArgs& a, device const T* k_in, device const T* v_in,
                                    device uchar* cold_k, device uchar* cold_v,
                                    device float* cold_ks, device float* cold_vs,
                                    device char* idx_kmin, device char* idx_kmax,
                                    device float* idx_smin, device float* idx_smax,
                                    device const float* signs, device uchar* sph_packed,
                                    device float* sph_scale, device half* sph_radii,
                                    threadgroup float* s_min, threadgroup float* s_max,
                                    int rel_b, int h, int tid) {
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const int B = a.B;
    const int D = a.D;
    const int blk = a.b_first + rel_b;
    const long blk_idx = long(h) * a.M + blk;
    const long in_head_base = long(h) * a.in_head_stride;
    const int tok_base = a.in_tok_start + rel_b * B;
    device float* sk = cold_ks + blk_idx * B;
    device float* sv = cold_vs + blk_idx * B;

    if (a.host_quant == 1) {
        const long blk_bytes = long(B) * (FC_D / 2);
        device uchar* dk = cold_k + blk_idx * blk_bytes;
        device uchar* dv = cold_v + blk_idx * blk_bytes;
        for (int t = sg; t < B; t += OASIS_NSG) {
            device const T* tk = k_in + in_head_base + long(tok_base + t) * a.in_tok_stride;
            device const T* tv = v_in + in_head_base + long(tok_base + t) * a.in_tok_stride;
            oasis_quant_vec_wht4(tk, signs, dk + long(t) * (FC_D / 2), sk + t, lane, FC_D);
            oasis_quant_vec_wht4(tv, signs, dv + long(t) * (FC_D / 2), sv + t, lane, FC_D);
        }
    } else {
        const long block_elems = long(B) * D;
        device char* dk = (device char*)cold_k + blk_idx * block_elems;
        device char* dv = (device char*)cold_v + blk_idx * block_elems;
        for (int t = sg; t < B; t += OASIS_NSG) {
            device const T* tk = k_in + in_head_base + long(tok_base + t) * a.in_tok_stride;
            device const T* tv = v_in + in_head_base + long(tok_base + t) * a.in_tok_stride;
            oasis_quant_token_int8(tk, tv, dk + long(t) * D, dv + long(t) * D, sk + t, sv + t, D, lane);
        }
    }

    if (a.index_mode == 1) {
        if (sg == 0) {
            oasis_seal_sphere(k_in + in_head_base + long(tok_base) * a.in_tok_stride, long(a.in_tok_stride),
                              signs, B, a.rope_dim, FC_D,
                              sph_packed + blk_idx * (FC_D / 2), sph_scale + blk_idx, sph_radii + blk_idx * 2, lane);
        }
    } else {
        for (int d = tid; d < D; d += OASIS_TPB) {
            float mn = INFINITY;
            float mx = -INFINITY;
            for (int t = 0; t < B; ++t) {
                const float fk = float(k_in[in_head_base + long(tok_base + t) * a.in_tok_stride + d]);
                if (fk < mn) mn = fk;
                if (fk > mx) mx = fk;
            }
            s_min[d] = mn;
            s_max[d] = mx;
        }
        OASIS_TG_BARRIER();
        oasis_seal_quest_int8(s_min, s_max, idx_kmin + blk_idx * D, idx_kmax + blk_idx * D,
                              idx_smin + blk_idx, idx_smax + blk_idx, D, sg, lane);
    }
}

kernel void oasis_prefill_full_blocks(
    constant OasisKArgs& a        [[buffer(0)]],
    device const uchar* k_in      [[buffer(1)]],
    device const uchar* v_in      [[buffer(2)]],
    device uchar* cold_k          [[buffer(3)]],
    device uchar* cold_v          [[buffer(4)]],
    device float* cold_ks         [[buffer(5)]],
    device float* cold_vs         [[buffer(6)]],
    device char*  idx_kmin        [[buffer(7)]],
    device char*  idx_kmax        [[buffer(8)]],
    device float* idx_smin        [[buffer(9)]],
    device float* idx_smax        [[buffer(10)]],
    device const float* signs     [[buffer(11)]],
    device uchar* sph_packed      [[buffer(12)]],
    device float* sph_scale       [[buffer(13)]],
    device half*  sph_radii       [[buffer(14)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 ntg   [[threads_per_threadgroup]]) {
    OASIS_TG float s_min[OASIS_MAX_D];
    OASIS_TG float s_max[OASIS_MAX_D];
    (void)ntg;
    const int rel_b = int(tgpig.x);
    const int h = int(tgpig.y);
    if (rel_b >= a.n_full || h >= a.H_kv) return;
    const int blk = a.b_first + rel_b;
    if (blk < 0 || blk >= a.M) return;
    const int tid = int(tpitg.x);
    if (a.in_f32 != 0) {
        oasis_prefill_full_impl(a, (device const float*)k_in, (device const float*)v_in, cold_k, cold_v, cold_ks, cold_vs,
                                idx_kmin, idx_kmax, idx_smin, idx_smax, signs, sph_packed, sph_scale, sph_radii,
                                s_min, s_max, rel_b, h, tid);
    } else {
        oasis_prefill_full_impl(a, (device const half*)k_in, (device const half*)v_in, cold_k, cold_v, cold_ks, cold_vs,
                                idx_kmin, idx_kmax, idx_smin, idx_smax, signs, sph_packed, sph_scale, sph_radii,
                                s_min, s_max, rel_b, h, tid);
    }
}

// ============================================================================
// 11. Prefill hot-slab population (sink, initial sparse, local ring, tail if trail == 0).
//     Grid: H_kv. TG budget: 0 B. flag0 = track Quest tail extrema.
// ============================================================================
template <typename T>
inline void oasis_copy_bind_block(constant OasisKArgs& a, device const T* k_in, device const T* v_in,
                                  device half* hot_k, device half* hot_v,
                                  device int* g2c, device int* c2g, device int* lrs,
                                  long in_head_base, long hot_head_base, int blk, int dst_slot, int tid) {
    const int B = a.B;
    const int D = a.D;
    const int tok_base = a.in_tok_start + (blk - a.b_first) * B;
    const long block_elems = long(B) * D;
    const long dst_base = hot_head_base + long(dst_slot) * a.slot_stride;
    for (long i = tid; i < block_elems; i += OASIS_TPB) {
        const long t = i / D;
        const long d = i - t * D;
        const long src = in_head_base + (long(tok_base) + t) * a.in_tok_stride + d;
        const long dst = dst_base + t * a.tok_stride + d;
        hot_k[dst] = half(float(k_in[src]));
        hot_v[dst] = half(float(v_in[src]));
    }
    if (tid == 0) {
        oasis_rebind(g2c, c2g, a.W, a.M, dst_slot, blk);
        lrs[dst_slot] = a.step;
    }
    OASIS_BARRIER();
}

template <typename T>
inline void oasis_prefill_populate_impl(constant OasisKArgs& a, device const T* k_in, device const T* v_in,
                                        device half* hot_k, device half* hot_v,
                                        device float* tail_min, device float* tail_max,
                                        device int* g2c_all, device int* c2g_all, device int* lrs_all,
                                        int h, int tid) {
    const int W = a.W;
    const int B = a.B;
    const int D = a.D;
    const int sink = a.sink;
    const int sparse = a.sparse;
    const bool is_ret = oasis_is_ret_head(a, h);
    const int head_local = is_ret ? a.local : a.local_only;
    const int lstart = is_ret ? (sink + sparse) : (W - head_local);
    const int tail_slot = W - 1;
    const int last_blk = a.final_n_blks - 1;
    const int ring_start = max(a.final_n_blks - head_local, sink);
    const int b_first = a.b_first;
    const int b_end = b_first + a.n_full;
    const long in_head_base = long(h) * a.in_head_stride;
    const long hot_head_base = long(h) * a.head_stride;
    device int* g2c = g2c_all + long(h) * W;
    device int* c2g = c2g_all + long(h) * a.M;
    device int* lrs = lrs_all + long(h) * W;

    const int sink_end = min(b_end, sink);
    for (int b = b_first; b < sink_end; ++b) {
        oasis_copy_bind_block(a, k_in, v_in, hot_k, hot_v, g2c, c2g, lrs, in_head_base, hot_head_base, b, b, tid);
    }
    if (is_ret && sparse > 0 && ring_start > sink) {
        const int sp_end = min(b_end, ring_start);
        const int sp_start = max(max(ring_start - sparse, sink), b_first);
        for (int b = sp_start; b < sp_end; ++b) {
            const int sp_slot = sink + ((b - sink) % sparse);
            // Every thread reads the slot state BEFORE thread 0 may rebind it in this iteration,
            // so the skip decision (and therefore barrier participation) stays uniform.
            const bool skip = (b_first > 0) && (g2c[sp_slot] >= 0);
            OASIS_BARRIER();
            if (skip) continue;
            oasis_copy_bind_block(a, k_in, v_in, hot_k, hot_v, g2c, c2g, lrs, in_head_base, hot_head_base, b, sp_slot, tid);
        }
    }
    if (head_local > 1 && last_blk > ring_start) {
        const int r_start = max(b_first, ring_start);
        const int r_end = min(b_end, last_blk);
        const int ring_cap = head_local - 1;
        for (int b = r_start; b < r_end; ++b) {
            const int r_slot = lstart + ((b - sink) % ring_cap);
            oasis_copy_bind_block(a, k_in, v_in, hot_k, hot_v, g2c, c2g, lrs, in_head_base, hot_head_base, b, r_slot, tid);
        }
    }
    if (a.trail == 0 && last_blk >= b_first && last_blk < b_end) {
        if (last_blk >= sink) {
            oasis_copy_bind_block(a, k_in, v_in, hot_k, hot_v, g2c, c2g, lrs, in_head_base, hot_head_base, last_blk, tail_slot, tid);
        }
        if (a.flag0 != 0) {
            const int tok_base = a.in_tok_start + (last_blk - b_first) * B;
            for (int d = tid; d < D; d += OASIS_TPB) {
                float mn = INFINITY;
                float mx = -INFINITY;
                for (int t = 0; t < B; ++t) {
                    const float fk = float(half(float(k_in[in_head_base + long(tok_base + t) * a.in_tok_stride + d])));
                    if (fk < mn) mn = fk;
                    if (fk > mx) mx = fk;
                }
                tail_min[long(h) * D + d] = mn;
                tail_max[long(h) * D + d] = mx;
            }
        }
    }
}

kernel void oasis_prefill_populate(
    constant OasisKArgs& a     [[buffer(0)]],
    device const uchar* k_in   [[buffer(1)]],
    device const uchar* v_in   [[buffer(2)]],
    device half*  hot_k        [[buffer(3)]],
    device half*  hot_v        [[buffer(4)]],
    device float* tail_min     [[buffer(5)]],
    device float* tail_max     [[buffer(6)]],
    device int*   g2c_all      [[buffer(7)]],
    device int*   c2g_all      [[buffer(8)]],
    device int*   lrs_all      [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 ntg   [[threads_per_threadgroup]]) {
    (void)ntg;
    const int h = int(tgpig.x);
    if (h >= a.H_kv) return;
    const int tid = int(tpitg.x);
    if (a.in_f32 != 0) {
        oasis_prefill_populate_impl(a, (device const float*)k_in, (device const float*)v_in, hot_k, hot_v,
                                    tail_min, tail_max, g2c_all, c2g_all, lrs_all, h, tid);
    } else {
        oasis_prefill_populate_impl(a, (device const half*)k_in, (device const half*)v_in, hot_k, hot_v,
                                    tail_min, tail_max, g2c_all, c2g_all, lrs_all, h, tid);
    }
}

// ============================================================================
// 12. Chunked-prefill materialization into dense GGML_HND [H_kv, total_kv_len, D] FP16:
//     [0, full_prefix): INT8 cold dequant (flag0 = 1) or skipped (flag0 = 0, WHT-INT4 pass)
//     [full_prefix, start_pos): open tail from hot slab; [start_pos, +n_tokens): current chunk;
//     rest: zero. Grid-stride over elements. TG budget: 0 B.
// ============================================================================
kernel void oasis_materialize(
    constant OasisKArgs& a       [[buffer(0)]],
    device const uchar* cold_k   [[buffer(1)]],
    device const uchar* cold_v   [[buffer(2)]],
    device const float* cold_ks  [[buffer(3)]],
    device const float* cold_vs  [[buffer(4)]],
    device const half* hot_k     [[buffer(5)]],
    device const half* hot_v     [[buffer(6)]],
    device const uchar* k_cur    [[buffer(7)]],
    device const uchar* v_cur    [[buffer(8)]],
    device half* dst_k           [[buffer(9)]],
    device half* dst_v           [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 ntg   [[threads_per_threadgroup]]) {
    const int D = a.D;
    const int B = a.B;
    const int T = a.total_kv_len;
    const int t0 = (a.flag0 != 0) ? 0 : a.full_prefix_tokens;
    const int span = T - t0;
    if (span <= 0) return;
    const long total = long(a.H_kv) * span * D;
    const long stride = long(a.n_items) * long(ntg.x);
    const int end_pos = a.start_pos + a.n_tokens;
    const bool f32 = a.in_f32 != 0;
    for (long i = long(tgpig.x) * long(ntg.x) + long(tpitg.x); i < total; i += stride) {
        const int d = int(i % D);
        const long ht = i / D;
        const int t = t0 + int(ht % span);
        const int h = int(ht / span);
        half kv = half(0.0f);
        half vv = half(0.0f);
        if (t < a.full_prefix_tokens) {
            const int blk = t / B;
            const int off = t - blk * B;
            const long tok = (long(h) * a.M + blk) * B + off;
            kv = half(float(((device const char*)cold_k)[tok * D + d]) * cold_ks[tok]);
            vv = half(float(((device const char*)cold_v)[tok * D + d]) * cold_vs[tok]);
        } else if (t < a.start_pos) {
            const long src = long(h) * a.head_stride + long(a.open_slot) * a.slot_stride +
                             long(t - a.full_prefix_tokens) * a.tok_stride + d;
            kv = hot_k[src];
            vv = hot_v[src];
        } else if (t < end_pos) {
            const long src = long(h) * a.in_head_stride + long(t - a.start_pos) * a.in_tok_stride + d;
            kv = half(oasis_load_in(k_cur, src, f32));
            vv = half(oasis_load_in(v_cur, src, f32));
        }
        const long dst = (long(h) * T + t) * D + d;
        dst_k[dst] = kv;
        dst_v[dst] = vv;
    }
}

// WHT-INT4 prefix dequant for materialization: one SIMD-group per token, grid-stride.
kernel void oasis_dequant_prefix_wht4(
    constant OasisKArgs& a       [[buffer(0)]],
    device const uchar* cold_k   [[buffer(1)]],
    device const uchar* cold_v   [[buffer(2)]],
    device const float* cold_ks  [[buffer(3)]],
    device const float* cold_vs  [[buffer(4)]],
    device const float* signs    [[buffer(5)]],
    device half* dst_k           [[buffer(6)]],
    device half* dst_v           [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 ntg   [[threads_per_threadgroup]]) {
    (void)ntg;
    const int P = a.full_prefix_tokens;
    if (P <= 0) return;
    const int B = a.B;
    const int D = FC_D;
    const int sg = int(tpitg.x) >> 5;
    const int lane = int(tpitg.x) & 31;
    const long total = long(a.H_kv) * P;
    const long n_sg = long(a.n_items) * OASIS_NSG;
    for (long g = long(tgpig.x) * OASIS_NSG + sg; g < total; g += n_sg) {
        const int h = int(g / P);
        const int t = int(g - long(h) * P);
        const int blk = t / B;
        const int off = t - blk * B;
        const long tok = (long(h) * a.M + blk) * B + off;
        const long dst = (long(h) * a.total_kv_len + t) * D;
        oasis_dequant_vec_wht4(cold_k + tok * (D / 2), cold_ks[tok], signs, dst_k + dst, lane, D);
        oasis_dequant_vec_wht4(cold_v + tok * (D / 2), cold_vs[tok], signs, dst_v + dst, lane, D);
    }
}

// ============================================================================
// 13. Truncate / import helpers.
// ============================================================================
// Re-seed hot slab slots (blk < max_valid_blk) from cold KV. Grid: (W, H_kv). TG: 0 B.
kernel void oasis_reseed(
    constant OasisKArgs& a       [[buffer(0)]],
    device const uchar* cold_k   [[buffer(1)]],
    device const uchar* cold_v   [[buffer(2)]],
    device const float* cold_ks  [[buffer(3)]],
    device const float* cold_vs  [[buffer(4)]],
    device const float* signs    [[buffer(5)]],
    device const int* g2c_all    [[buffer(6)]],
    device half* hot_k           [[buffer(7)]],
    device half* hot_v           [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 ntg   [[threads_per_threadgroup]]) {
    (void)ntg;
    const int slot = int(tgpig.x);
    const int h = int(tgpig.y);
    if (slot >= a.W || h >= a.H_kv) return;
    const int src_b = g2c_all[long(h) * a.W + slot];
    if (src_b < 0 || src_b >= a.M || src_b >= a.max_valid_blk) return;
    const int tid = int(tpitg.x);
    const int B = a.B;
    const int D = a.D;
    const long src_blk = long(h) * a.M + src_b;
    device const float* sk = cold_ks + src_blk * B;
    device const float* sv = cold_vs + src_blk * B;
    const long dst_base = long(h) * a.head_stride + long(slot) * a.slot_stride;
    if (a.host_quant == 1) {
        const int sg = tid >> 5;
        const int lane = tid & 31;
        const long blk_bytes = long(B) * (FC_D / 2);
        for (int t = sg; t < B; t += OASIS_NSG) {
            oasis_dequant_vec_wht4(cold_k + src_blk * blk_bytes + long(t) * (FC_D / 2), sk[t], signs,
                                   hot_k + dst_base + long(t) * a.tok_stride, lane, FC_D);
            oasis_dequant_vec_wht4(cold_v + src_blk * blk_bytes + long(t) * (FC_D / 2), sv[t], signs,
                                   hot_v + dst_base + long(t) * a.tok_stride, lane, FC_D);
        }
    } else {
        const long block_elems = long(B) * D;
        device const char* bk = (device const char*)cold_k + src_blk * block_elems;
        device const char* bv = (device const char*)cold_v + src_blk * block_elems;
        for (long i = tid; i < block_elems; i += OASIS_TPB) {
            const long t = i / D;
            const long d = i - t * D;
            const long o = dst_base + t * a.tok_stride + d;
            hot_k[o] = half(float(bk[i]) * sk[t]);
            hot_v[o] = half(float(bv[i]) * sv[t]);
        }
    }
}

// Zero open-slot tokens [open_valid, B) and recompute FP32 tail extrema over [0, open_valid).
// Grid: H_kv. TG: 0 B. flag0 = track Quest tail extrema.
kernel void oasis_truncate_open(
    constant OasisKArgs& a     [[buffer(0)]],
    device half*  hot_k        [[buffer(1)]],
    device half*  hot_v        [[buffer(2)]],
    device float* tail_min     [[buffer(3)]],
    device float* tail_max     [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 ntg   [[threads_per_threadgroup]]) {
    (void)ntg;
    const int h = int(tgpig.x);
    if (h >= a.H_kv) return;
    const int D = a.D;
    const long base = long(h) * a.head_stride + long(a.open_slot) * a.slot_stride;
    const bool track = a.flag0 != 0;
    for (int d = int(tpitg.x); d < D; d += OASIS_TPB) {
        if (track) {
            float mn = INFINITY;
            float mx = -INFINITY;
            for (int t = 0; t < a.open_valid; ++t) {
                const float fk = float(hot_k[base + long(t) * a.tok_stride + d]);
                if (fk < mn) mn = fk;
                if (fk > mx) mx = fk;
            }
            tail_min[long(h) * D + d] = (a.open_valid > 0) ? mn : 0.0f;
            tail_max[long(h) * D + d] = (a.open_valid > 0) ? mx : 0.0f;
        }
        for (int t = a.open_valid; t < a.B; ++t) {
            const long o = base + long(t) * a.tok_stride + d;
            hot_k[o] = half(0.0f);
            hot_v[o] = half(0.0f);
        }
    }
}

// Generic 16-bit copy of n_items elements. The host binds 4-byte-aligned buffer offsets and
// passes the residual element shift (0 or 1) in src_off / dst_off. count = #threadgroups. TG: 0 B.
kernel void oasis_copy_u16(
    constant OasisKArgs& a     [[buffer(0)]],
    device const ushort* src   [[buffer(1)]],
    device ushort* dst         [[buffer(2)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 ntg   [[threads_per_threadgroup]]) {
    const long n = long(a.n_items);
    const long stride = long(a.count) * long(ntg.x);
    device const ushort* s = src + a.src_off;
    device ushort* d = dst + a.dst_off;
    for (long i = long(tgpig.x) * long(ntg.x) + long(tpitg.x); i < n; i += stride) d[i] = s[i];
}

// ============================================================================
// 14. Prefill attention inputs (match ggml-cuda/oasiskv.cu builders). Grid: n_tokens. TG: 0 B.
// ============================================================================
kernel void oasis_prefill_mask(
    constant OasisKArgs& a     [[buffer(0)]],
    device half* mask_out      [[buffer(1)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 ntg   [[threads_per_threadgroup]]) {
    (void)ntg;
    const int r = int(tgpig.x);
    if (r >= a.n_tokens) return;
    device half* row = mask_out + long(r) * a.total_kv_len;
    const int end_pos = a.start_pos + a.n_tokens;
    for (int j = int(tpitg.x); j < a.total_kv_len; j += OASIS_TPB) {
        const bool valid = (j < a.start_pos) || (j < end_pos && (a.causal == 0 || (j - a.start_pos) <= r));
        row[j] = valid ? half(0.0f) : half(-INFINITY);
    }
}

kernel void oasis_prefill_rel_pos(
    constant OasisKArgs& a     [[buffer(0)]],
    device int* rel_out        [[buffer(1)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 ntg   [[threads_per_threadgroup]]) {
    (void)ntg;
    const int r = int(tgpig.x);
    if (r >= a.n_tokens) return;
    device int* row = rel_out + long(r) * a.total_kv_len;
    const int q_pos = a.start_pos + r;
    const int end_pos = a.start_pos + a.n_tokens;
    const int ext = a.n_rel_extent;
    for (int j = int(tpitg.x); j < a.total_kv_len; j += OASIS_TPB) {
        const int dist = (j < end_pos) ? (q_pos - j) : -1;
        row[j] = (dist >= 0 && dist < ext) ? dist : ext;
    }
}

// ============================================================================
// 15. Sparse MTP / speculative verify kernels (1-slot slice per dispatch). TG: 0 B.
//     oasis_verify_assemble_kv: assemble dst[H_kv, N_kv, D] FP16 from
//       [0, W*B)         <- slot's hot_k/v (HND or NHD via head/slot/tok strides)
//       [W*B, W*B + K)   <- k_cur/v_cur (F32 [K, H_kv, D]) or owner_k/v (FP16 [H_kv, K, D])
//       [W*B + K, N_kv)  <- 0
//     flag0 = is_shared; count = stash_owner; total_kv_len = N_kv; n_tokens = K; n_items = gx.
// ============================================================================
kernel void oasis_verify_assemble_kv(
    constant OasisKArgs& a       [[buffer(0)]],
    device const half*  hot_k    [[buffer(1)]],
    device const half*  hot_v    [[buffer(2)]],
    device const float* k_cur    [[buffer(3)]],
    device const float* v_cur    [[buffer(4)]],
    device half*        owner_k  [[buffer(5)]],
    device half*        owner_v  [[buffer(6)]],
    device half*        dst_k    [[buffer(7)]],
    device half*        dst_v    [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 ntg   [[threads_per_threadgroup]]) {
    const int H_kv = a.H_kv;
    const int D = a.D;
    const int B = a.B;
    const int W_toks = a.W * B;
    const int K = a.n_tokens;
    const int N_kv = a.total_kv_len;
    const bool is_shared = a.flag0 != 0;
    const bool stash_owner = a.count != 0;
    const long total = long(H_kv) * N_kv * D;
    const long stride = long(a.n_items) * long(ntg.x);
    for (long i = long(tgpig.x) * long(ntg.x) + long(tpitg.x); i < total; i += stride) {
        const int d = int(i % D);
        const long ht = i / D;
        const int s = int(ht % N_kv);
        const int h = int(ht / N_kv);
        half kv = half(0.0f);
        half vv = half(0.0f);
        if (s < W_toks) {
            const int blk_slot = s / B;
            const int tok_off = s - blk_slot * B;
            const long src = long(h) * a.head_stride + long(blk_slot) * a.slot_stride +
                             long(tok_off) * a.tok_stride + d;
            kv = hot_k[src];
            vv = hot_v[src];
        } else if (s < W_toks + K) {
            const int t = s - W_toks;
            const long cur_idx = (long(t) * H_kv + h) * D + d;
            if (is_shared) {
                kv = owner_k[cur_idx];
                vv = owner_v[cur_idx];
            } else {
                kv = half(k_cur[cur_idx]);
                vv = half(v_cur[cur_idx]);
                if (stash_owner) {
                    owner_k[cur_idx] = kv;
                    owner_v[cur_idx] = vv;
                }
            }
        }
        dst_k[i] = kv;
        dst_v[i] = vv;
    }
}

// Sparse verify mask [mask_heads, K, N_kv] FP16 + optional rel_pos [K, N_kv] I32.
// Grid: (K, mask_heads). flag0 = has_hot_mask; count = write_rel_pos.
kernel void oasis_verify_mask_relpos(
    constant OasisKArgs& a       [[buffer(0)]],
    device const half* hot_mask  [[buffer(1)]],
    device const int*  hot_rel   [[buffer(2)]],
    device half*       dst_mask  [[buffer(3)]],
    device int*        dst_rel   [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 ntg   [[threads_per_threadgroup]]) {
    (void)ntg;
    const int t = int(tgpig.x);
    const int mh = int(tgpig.y);
    const int K = a.n_tokens;
    if (t >= K || mh >= a.mask_heads) return;
    const int W_toks = a.W * a.B;
    const int N_kv = a.total_kv_len;
    const bool has_hot_mask = a.flag0 != 0;
    const bool causal = a.causal != 0;
    device half* dst_m_row = dst_mask + (long(mh) * K + t) * N_kv;
    device const half* src_m_row = has_hot_mask ? (hot_mask + long(mh) * a.mask_n_q_pad * W_toks) : nullptr;
    for (int j = int(tpitg.x); j < N_kv; j += OASIS_TPB) {
        half mv = half(-INFINITY);
        if (j < W_toks) {
            mv = has_hot_mask ? src_m_row[j] : half(0.0f);
        } else if (j < W_toks + K) {
            const int s = j - W_toks;
            mv = (!causal || s <= t) ? half(0.0f) : half(-INFINITY);
        }
        dst_m_row[j] = mv;
    }
    if (mh == 0 && a.count != 0 && a.n_rel_extent > 0) {
        const int ext = a.n_rel_extent;
        device int* dst_r_row = dst_rel + long(t) * N_kv;
        for (int j = int(tpitg.x); j < N_kv; j += OASIS_TPB) {
            int val = ext;
            if (j < W_toks) {
                const int d_prev = hot_rel[j];
                if (d_prev >= 0 && d_prev < ext) {
                    const int d = d_prev + t + 1;
                    val = (d < ext) ? d : ext;
                }
            } else if (j < W_toks + K) {
                const int s = j - W_toks;
                const int d = t - s;
                val = (d >= 0 && d < ext) ? d : ext;
            }
            dst_r_row[j] = val;
        }
    }
}

#endif  // !OASIS_METAL_ARGS_ONLY
