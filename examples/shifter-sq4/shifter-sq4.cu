#include "shifter-sq4.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>

namespace {

constexpr int k = 5120;
constexpr int intermediate = 17408;
constexpr int row_bytes = k/32*17;

__device__ float load_bf16(uint16_t x) {
    return __uint_as_float(unsigned(x) << 16);
}

using activations = shifter_ffn_a8;

struct result {
    int * accum;
    float * output;
    uint16_t * stored;
};

__device__ void hadamard_warp(const uint16_t * x, const uint16_t * signs, float (&v)[16]) {
    const int lane = threadIdx.x%32;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int c = 32*j + lane;
        float h = load_bf16(x[c])*load_bf16(signs[c]);
        #pragma unroll
        for (int stride = 1; stride < 32; stride *= 2) {
            const float other = __shfl_xor_sync(0xffffffff, h, stride);
            h = lane & stride ? other - h : h + other;
        }
        v[j] = h;
    }
    #pragma unroll
    for (int stride = 1; stride < 16; stride *= 2) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (!(j & stride)) {
                const float lo = v[j], hi = v[j+stride];
                v[j] = lo + hi;
                v[j+stride] = lo - hi;
            }
        }
    }
}

template<int width, bool paired = false>
__global__ void quantize(const uint16_t * x, const uint16_t * signs, const uint16_t * scale_in, activations a,
                         const uint16_t * up_signs = nullptr, const uint16_t * up_scale = nullptr, activations up = {}) {
    __shared__ union {
        float z[width == k ? k : 1];
        uint16_t rotated[width];
    } work;
    __shared__ float warp_values[8], threshold, scale;
    __shared__ int warp_counts[8], count, slots[32], filled;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int t = blockIdx.x;
    if (paired && blockIdx.y) {
        signs = up_signs;
        scale_in = up_scale;
        a = up;
    }
    if constexpr (width == k) {
        for (int j = tid; j < width; j += 256) {
            work.z[j] = load_bf16(x[size_t(t)*width + j])*load_bf16(signs[j]);
        }
        __syncthreads();
        for (int stride = 1; stride < 512; stride *= 2) {
            const int first = 2*(tid & ~(stride-1)) + (tid & (stride-1));
            for (int j = first; j < width; j += 512) {
                const float u = work.z[j], v = work.z[j+stride];
                work.z[j] = u + v;
                work.z[j+stride] = u - v;
            }
            __syncthreads();
        }
        for (int j = tid; j < width; j += 256) {
            const float h = __bfloat162float(__float2bfloat16_rn(work.z[j]*0x1.6a09e6p-5f));
            work.z[j] = h*load_bf16(scale_in[j]);
        }
    } else {
        // A warp rotates one H512 group in registers so the wide projection fits in 48 KiB.
        for (int base = 512*warp; base < width; base += 8*512) {
            float v[16];
            hadamard_warp(x+size_t(t)*width+base, signs+base, v);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                work.rotated[base+32*j+lane] = __bfloat16_as_ushort(__float2bfloat16_rn(v[j]*0x1.6a09e6p-5f));
            }
        }
        __syncthreads();
    }
    const auto value = [&](int j) {
        if constexpr (width == k) {
            return work.z[j];
        } else {
            return load_bf16(work.rotated[j])*load_bf16(scale_in[j]);
        }
    };
    float energy = 0;
    for (int j = tid; j < width; j += 256) {
        const float z = value(j);
        energy = __fmaf_rn(z, z, energy);
    }
    for (int off = 16; off; off /= 2) {
        energy += __shfl_down_sync(0xffffffff, energy, off);
    }
    if (!lane) {
        warp_values[warp] = energy;
    }
    __syncthreads();
    if (!tid) {
        float total = 0;
        for (float sum : warp_values) {
            total += sum;
        }
        threshold = total >= 0x1p-117f ? 6.f*__fsqrt_rn(__fdiv_rn(total, float(width))) : CUDART_INF_F;
    }
    __syncthreads();
    for (;;) {
        float peak = 0;
        int n = 0;
        for (int j = tid; j < width; j += 256) {
            const float v = fabsf(value(j));
            if (v > threshold) {
                ++n;
            } else {
                peak = fmaxf(peak, v);
            }
        }
        for (int off = 16; off; off /= 2) {
            peak = fmaxf(peak, __shfl_down_sync(0xffffffff, peak, off));
            n += __shfl_down_sync(0xffffffff, n, off);
        }
        if (!lane) {
            warp_values[warp] = peak;
            warp_counts[warp] = n;
        }
        __syncthreads();
        if (!tid) {
            count = 0;
            filled = 0;
            peak = 0;
            for (int w = 0; w < 8; ++w) {
                count += warp_counts[w];
                peak = fmaxf(peak, warp_values[w]);
            }
            if (count > 32) {
                threshold *= 2;
            }
            scale = fmaxf(__fdiv_rn(peak, 127.f), 1e-30f);
        }
        __syncthreads();
        if (count <= 32) {
            break;
        }
    }
    const float inv = __fdiv_rn(1.f, scale);
    for (int j = tid; j < width; j += 256) {
        const float z = value(j);
        const bool outlier = fabsf(z) > threshold;
        a.codes[size_t(t)*width+j] = outlier ? 0 : max(-127, min(127, __float2int_rn(z*inv)));
        if (outlier) {
            slots[atomicAdd(&filled, 1)] = j;
        }
    }
    if (!tid) {
        a.counts[t] = count;
        a.scales[t] = scale;
    }
    if (count) {
        __syncthreads();
        if (warp == 0) {
            const int col = lane < count ? slots[lane] : width;
            int rank = 0;
            for (int i = 0; i < count; ++i) {
                rank += __shfl_sync(0xffffffff, col, i) < col;
            }
            if (lane < count) {
                a.columns[size_t(t)*32+rank] = col;
                a.values[size_t(t)*32+rank] = value(col);
            }
        }
    }
}

__device__ __forceinline__ int2 decode_nibbles(unsigned word, unsigned state) {
    const int shift = 1 + (state >> 1);
    const unsigned bias = (128 - (8 << shift) + ((state & 1) << (shift-1)))*0x01010101u;
    const unsigned low  = ((word      & 0x0f0f0f0fu) ^ 0x08080808u);
    const unsigned high = (((word>>4) & 0x0f0f0f0fu) ^ 0x08080808u);
    const unsigned lo = ((low  << shift) + bias) ^ 0x80808080u;
    const unsigned hi = ((high << shift) + bias) ^ 0x80808080u;
    return make_int2(__byte_perm(lo, hi, 0x5140), __byte_perm(lo, hi, 0x7362));
}

// Each group holds eight nibbles. The block's last byte has two state bits per group.
__device__ int2 unpack8(const uint8_t * row, int group) {
    const int block = (group/4)*17;
    const int offset = block + (group%4)*4;
    const auto * aligned = reinterpret_cast<const unsigned *>(row + (offset & ~3));
    const unsigned word = __funnelshift_r(aligned[0], aligned[1], (offset%4)*8);
    return decode_nibbles(word, (row[block+16] >> (2*(group%4))) & 3);
}

__device__ __forceinline__ unsigned decode_four_sq5(unsigned word, int shift, unsigned bias) {
    const unsigned lanes = (word & 31) | ((word & 0x3e0) << 3) | ((word & 0x7c00) << 6) | ((word & 0xf8000) << 9);
    return (((lanes ^ 0x10101010u) << shift) + bias) ^ 0x80808080u;
}

// Eight consecutive five-bit codes occupy five bytes, followed by other groups or the block state.
__device__ int2 unpack8_sq5(const uint8_t * row, int group) {
    const int block = (group/4)*21;
    const int offset = block + (group%4)*5;
    const auto * aligned = reinterpret_cast<const unsigned *>(row + (offset & ~3));
    const unsigned word = __funnelshift_r(aligned[0], aligned[1], (offset%4)*8);
    const unsigned high = (word >> 20) | (unsigned(row[offset+4]) << 12);
    const unsigned state = (row[block+20] >> (2*(group%4))) & 3;
    const int shift = 1 + (state >> 1);
    const unsigned bias = (128 - (16 << shift) + ((state & 1) << (shift-1)))*0x01010101u;
    return make_int2(decode_four_sq5(word, shift, bias), decode_four_sq5(high, shift, bias));
}

template<int bits>
__device__ int weight_code(const uint8_t * row, int j) {
    const uint8_t * block = row + j/32*(4*bits+1);
    const int bit = (j%32)*bits;
    int q = block[bit/8];
    if constexpr (bits == 5) {
        q |= int(block[bit/8+1]) << 8;
    }
    q = (q >> (bit%8)) & ((1 << bits)-1);
    const int sign = 1 << (bits-1);
    const int state = (block[4*bits] >> (2*(j/8%4))) & 3;
    return (2*((q ^ sign)-sign) + (state & 1))*(1 << (state >> 1));
}

template<int bits>
__device__ float scaled_dot(int sum, const uint8_t * row, activations a, int t) {
    float correction = 0;
    for (int n = 0; n < a.counts[t]; ++n) {
        const size_t slot = size_t(t)*32+n;
        const int j = a.columns[slot];
        const int w = weight_code<bits>(row, j);
        correction = __fmaf_rn(float(w), a.values[slot], correction);
    }
    return __fadd_rn(__fmul_rn(float(sum), a.scales[t]), correction);
}

__device__ void finish(int sum, const uint8_t * row, float row_scale, activations a, int t, size_t i, result dst) {
    const float y = scaled_dot<4>(sum, row, a, t)*row_scale;
    if (dst.accum) {
        dst.accum[i] = sum;
    }
    if (dst.output) {
        dst.output[i] = y;
    }
    dst.stored[i] = __bfloat16_as_ushort(__float2bfloat16_rn(y));
}

__device__ __forceinline__ int dot8(int2 w, int2 v, int sum) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(w.x, v.x, __dp4a(w.y, v.y, sum));
#else
    for (int j = 0; j < 4; ++j) {
        sum += int8_t(w.x >> (8*j))*int8_t(v.x >> (8*j)) + int8_t(w.y >> (8*j))*int8_t(v.y >> (8*j));
    }
    return sum;
#endif
}

template<int bits, int width>
__device__ int warp_sum(const uint8_t * row, const int2 * x) {
    const int lane = threadIdx.x%32;
    int sum = 0;
    for (int g = lane; g < width/8; g += 32) {
        const int2 w = bits == 4 ? unpack8(row, g) : unpack8_sq5(row, g);
        sum = dot8(w, x[g], sum);
    }
    for (int off = 16; off; off /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, off);
    }
    return sum;
}

__device__ void warp_dot(int r, int t, int rows, const uint8_t * packed, const uint16_t * scale_out,
                         activations a, result dst) {
    const int lane = threadIdx.x%32;
    const uint8_t * row = packed + size_t(r)*row_bytes;
    const auto * x = reinterpret_cast<const int2 *>(a.codes + size_t(t)*k);
    const int sum = warp_sum<4,k>(row, x);
    if (!lane) {
        finish(sum, row, load_bf16(scale_out[r]), a, t, size_t(t)*rows+r, dst);
    }
}

__global__ void decode(int rows, int token_start, const uint8_t * packed, const uint16_t * scale_out,
                       activations a, result dst) {
    const int r = blockIdx.x*8 + threadIdx.x/32;
    if (r < rows) {
        warp_dot(r, token_start+blockIdx.y, rows, packed, scale_out, a, dst);
    }
}

// Decode only the current 64x128 weight tile into shared memory for signed INT8 MMA.
__global__ void prefill(int rows, int token_start, int tiled_tokens, const uint8_t * packed, const uint16_t * scale_out,
                        activations a, result dst) {
#if __CUDA_ARCH__ >= 750
    namespace mma = nvcuda::wmma;
    constexpr int m = 64, n = 32, chunk = 128;
    __shared__ union alignas(32) {
        signed char w[chunk/16][m][16];
        int sums[m][n];
    } tile;
    __shared__ alignas(32) signed char input[chunk/16][n][16];
    const int tid = threadIdx.x, warp = tid/32;
    const int r0 = blockIdx.x*m, t0 = token_start + blockIdx.y*n;
    const bool second = t0+16 < tiled_tokens;
    mma::fragment<mma::accumulator,16,16,16,int> sums[2];
    mma::fill_fragment(sums[0], 0);
    mma::fill_fragment(sums[1], 0);
    for (int base = 0; base < k; base += chunk) {
        for (int g = tid; g < m*chunk/8; g += 128) {
            const int r = g/(chunk/8), col = (g%(chunk/8))*8;
            auto * w = reinterpret_cast<int2 *>(&tile.w[col/16][r][col%16]);
            *w = r0+r < rows ? unpack8(packed + size_t(r0+r)*row_bytes, (base+col)/8) : make_int2(0, 0);
        }
        for (int g = tid; g < (second ? n : 16)*chunk/16; g += 128) {
            const int t = g/(chunk/16), part = g%(chunk/16);
            *reinterpret_cast<int4 *>(input[part][t]) =
                *reinterpret_cast<const int4 *>(a.codes + size_t(t0+t)*k + base+part*16);
        }
        __syncthreads();
        for (int j = 0; j < chunk; j += 16) {
            mma::fragment<mma::matrix_a,16,16,16,signed char,mma::row_major> w;
            mma::load_matrix_sync(w, tile.w[j/16][warp*16], 16);
            for (int b = 0; b < (second ? 2 : 1); ++b) {
                mma::fragment<mma::matrix_b,16,16,16,signed char,mma::col_major> x;
                mma::load_matrix_sync(x, input[j/16][b*16], 16);
                mma::mma_sync(sums[b], w, x, sums[b]);
            }
        }
        __syncthreads();
    }
    for (int b = 0; b < (second ? 2 : 1); ++b) {
        mma::store_matrix_sync(&tile.sums[warp*16][b*16], sums[b], n, mma::mem_row_major);
    }
    __syncthreads();
    for (int i = tid; i < m*(second ? n : 16); i += 128) {
        const int r = r0+i%m, t = t0+i/m;
        if (r < rows) {
            finish(tile.sums[i%m][i/m], packed + size_t(r)*row_bytes, load_bf16(scale_out[r]),
                   a, t, size_t(t)*rows+r, dst);
        }
    }
#else
    // The backend can ship older virtual architectures for forward JIT.
    const int r0 = blockIdx.x*64, t0 = token_start + blockIdx.y*32;
    for (int t = t0; t < min(t0+32, tiled_tokens); ++t) {
        for (int r = r0+threadIdx.x/32; r < min(r0+64, rows); r += 4) {
            warp_dot(r, t, rows, packed, scale_out, a, dst);
        }
    }
#endif
}

// Keep one copy of the sparse correction loop for the four output slices.
__device__ __noinline__ void finish_32_tokens(int rows, int first_row, int first_token, const int * sums,
        const uint8_t * packed, const uint16_t * scale_out, activations a, result dst) {
    for (int i = threadIdx.x; i < 128*32; i += blockDim.x) {
        const int r = first_row+i%128, t = first_token+i/128;
        if (r < rows) {
            finish(sums[i], packed + size_t(r)*row_bytes, load_bf16(scale_out[r]), a, t, size_t(t)*rows+r, dst);
        }
    }
}

// Each four-lane group loads one packed row. The same fragment layout serves SQ4 and SQ5.
template<int bits, int width, int token_tile, bool padded>
__device__ void mma_tile(int rows, int tokens, int first_token, int row, int worker, int workers,
                         const uint8_t * packed, activations a, int (&input)[4][2][token_tile][4],
                         int (&sums)[token_tile/8][4]) {
#if __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x%32, part = lane%4;
    for (int base = 0; base < width; base += 128) {
        for (int i = worker; i < token_tile*8; i += workers) {
            const int t = i/8, col = i%8;
            *reinterpret_cast<int4 *>(input[col/2][col%2][t]) =
                *reinterpret_cast<const int4 *>(a.codes + size_t(padded ? min(first_token+t, tokens-1) : first_token+t)*width + base+16*col);
        }
        [[maybe_unused]] unsigned words[2][5];
        if constexpr (bits == 4) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const auto * src = reinterpret_cast<const unsigned *>(packed + size_t(min(row+8*h, rows-1))*(width/32*17))
                                   + (base/128)*17;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    words[h][i] = src[4*i+part];
                }
                words[h][4] = src[16];
            }
        }
        __syncthreads();
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int w[4];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                int2 q;
                if constexpr (bits == 4) {
                    // The state byte advances through lane zero's following word at each step.
                    const unsigned head = __shfl_sync(0xffffffff, words[h][step+1], 0, 4);
                    const unsigned word = words[h][step];
                    const unsigned next = __shfl_down_sync(0xffffffff, word, 1, 4);
                    q = decode_nibbles(__funnelshift_r(word, part == 3 ? head : next, 8*step), (head >> (8*step+2*part)) & 3);
                } else {
                    q = unpack8_sq5(packed + size_t(row+8*h)*(width/32*21), (base+32*step)/8+part);
                }

                // Transpose four adjacent groups of eight into the two K halves of the MMA fragment.
                const int neighbor = __shfl_xor_sync(0xffffffff, (part & 1) ? q.x : q.y, 1);
                const int lo = (part & 1) ? neighbor : q.x;
                const int hi = (part & 1) ? q.y : neighbor;
                const int other = __shfl_xor_sync(0xffffffff, (part & 2) ? lo : hi, 2);
                w[h]   = (part & 2) ? other : lo;
                w[h+2] = (part & 2) ? hi : other;
            }
            #pragma unroll
            for (int b = 0; b < token_tile/8; ++b) {
                const int t = 8*b+lane/4;
                int * s = sums[b];
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(s[0]), "+r"(s[1]), "+r"(s[2]), "+r"(s[3])
                    : "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(input[step][0][t][part]), "r"(input[step][1][t][part]));
            }
        }
        __syncthreads();
    }
#endif
}

// Four SQ4 blocks occupy 17 aligned words. Each four-lane group loads one row.
__global__ void prefill_128(int rows, const uint8_t * packed, const uint16_t * scale_out, activations a, result dst) {
    constexpr int width = 128;
    const int first_row = blockIdx.x*width, first_token = blockIdx.y*width;
#if __CUDA_ARCH__ >= 800
    __shared__ union alignas(16) {
        int codes[4][2][width][4];
        int sums[32*width];
    } tile;
    const int lane = threadIdx.x%32, part = lane%4;
    const int row = first_row + threadIdx.x/32*16 + lane/4;
    int sums[width/8][4]{};
    mma_tile<4,k,width,false>(rows, 0, first_token, row, threadIdx.x, blockDim.x, packed, a, tile.codes, sums);
    #pragma unroll
    for (int slice = 0; slice < 4; ++slice) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int r = row-first_row+8*(s/2), t = 8*b+2*part+s%2;
                tile.sums[t*width+r] = sums[4*slice+b][s];
            }
        }
        __syncthreads();
        finish_32_tokens(rows, first_row, first_token+32*slice, tile.sums, packed, scale_out, a, dst);
        __syncthreads();
    }
#else
    for (int t = first_token; t < first_token+width; ++t) {
        for (int r = first_row + threadIdx.x/32; r < min(first_row+width, rows); r += blockDim.x/32) {
            warp_dot(r, t, rows, packed, scale_out, a, dst);
        }
    }
#endif
}

struct ffn_projection {
    shifter_ffn_weight w;
    activations a;
    int * accum;
    float * output;
};

__device__ uint16_t swiglu(float gate, float up) {
    return __bfloat16_as_ushort(__float2bfloat16_rn((gate/(1.f + expf(-gate)))*up));
}

template<int bits>
__device__ float ffn_value(ffn_projection p, int sum, int r, int t, size_t i, const uint16_t * residual,
                           uint16_t * block) {
    constexpr int width = bits == 4 ? k : intermediate;
    const auto * row = p.w.packed + size_t(r)*(width/32*(bits*4+1));
    const float corrected = scaled_dot<bits>(sum, row, p.a, t);
    const float scale = load_bf16(p.w.scale_out[r]);
    const float value = __fmul_rn(corrected, scale);
    if (p.accum) {
        p.accum[i] = sum;
    }
    if (p.output) {
        p.output[i] = value;
    }
    if constexpr (bits == 5) {
        const float added = __fmaf_rn(corrected, scale, load_bf16(residual[i]));
        block[i] = __bfloat16_as_ushort(__float2bfloat16_rn(added));
    }
    return value;
}

template<int bits, bool paired>
__device__ void ffn_gemv_row(int r, int t, ffn_projection first, ffn_projection up,
                             const uint16_t * residual, uint16_t * stored) {
    constexpr int width = bits == 4 ? k : intermediate, rows = bits == 4 ? intermediate : k;
    const auto dot = [&](ffn_projection p) {
        return warp_sum<bits,width>(p.w.packed + size_t(r)*(width/32*(bits*4+1)),
                                    reinterpret_cast<const int2 *>(p.a.codes + size_t(t)*width));
    };
    const int gsum = dot(first);
    [[maybe_unused]] const int usum = paired ? dot(up) : 0;
    if (threadIdx.x%32 == 0) {
        const size_t i = size_t(t)*rows+r;
        const float value = ffn_value<bits>(first, gsum, r, t, i, residual, stored);
        if constexpr (paired) {
            stored[i] = swiglu(value, ffn_value<4>(up, usum, r, t, i, nullptr, nullptr));
        }
    }
}

template<int bits, bool paired>
__global__ void ffn_decode(ffn_projection first, ffn_projection up, const uint16_t * residual, uint16_t * stored) {
    ffn_gemv_row<bits,paired>(blockIdx.x*8+threadIdx.x/32, blockIdx.y, first, up, residual, stored);
}

// Half of the warps own each branch in paired mode. They exchange reduced integers before the SwiGLU store.
template<int bits, bool paired>
__global__ void ffn_prefill(int tokens, ffn_projection first, ffn_projection up, const uint16_t * residual,
                            uint16_t * stored) {
    constexpr int width = bits == 4 ? k : intermediate, rows = bits == 4 ? intermediate : k;
    constexpr int tile_rows = paired ? 64 : 128, tile_tokens = 128;
    const int first_row = blockIdx.x*tile_rows, first_token = blockIdx.y*tile_tokens;
#if __CUDA_ARCH__ >= 800
    constexpr int branches = paired ? 2 : 1, workers = 256/branches;
    __shared__ union alignas(16) {
        int codes[branches][4][2][tile_tokens][4];
        int sums[branches][32*tile_rows];
    } tile;
    const int branch = threadIdx.x/workers, worker = threadIdx.x%workers;
    const auto p = branch ? up : first;
    const int lane = threadIdx.x%32, part = lane%4;
    const int row = worker/32*16 + lane/4;
    int sums[tile_tokens/8][4]{};
    mma_tile<bits,width,tile_tokens,true>(rows, tokens, first_token, first_row+row, worker, workers,
                                          p.w.packed, p.a, tile.codes[branch], sums);
    #pragma unroll
    for (int slice = 0; slice < 4; ++slice) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = 8*b + 2*part + j%2, r = row + 8*(j/2);
                tile.sums[branch][t*tile_rows+r] = sums[slice*4+b][j];
            }
        }
        __syncthreads();
        for (int idx = threadIdx.x; idx < 32*tile_rows; idx += blockDim.x) {
            const int t = first_token + slice*32 + idx/tile_rows, r = first_row + idx%tile_rows;
            if (t < tokens) {
                const size_t i = size_t(t)*rows+r;
                const float g = ffn_value<bits>(first, tile.sums[0][idx], r, t, i, residual, stored);
                if constexpr (paired) {
                    stored[i] = swiglu(g, ffn_value<4>(up, tile.sums[1][idx], r, t, i, nullptr, nullptr));
                }
            }
        }
        __syncthreads();
    }
#else
    for (int t = first_token; t < min(tokens, first_token+tile_tokens); ++t) {
        for (int r = first_row+threadIdx.x/32; r < first_row+tile_rows; r += blockDim.x/32) {
            ffn_gemv_row<bits,paired>(r, t, first, up, residual, stored);
        }
    }
#endif
}

template<int bits, bool paired = false>
void ffn_project(int tokens, ffn_projection p, ffn_projection up, const uint16_t * residual, uint16_t * stored,
                 cudaStream_t stream) {
    constexpr int rows = bits == 4 ? intermediate : k, tile_rows = paired ? 64 : 128;
    if (tokens < 16) {
        ffn_decode<bits,paired><<<dim3(rows/8, tokens),256,0,stream>>>(p, up, residual, stored);
    } else {
        ffn_prefill<bits,paired><<<dim3(rows/tile_rows, (tokens+127)/128),256,0,stream>>>(tokens, p, up, residual, stored);
    }
}

__global__ void separate_swiglu(size_t n, const float * gate, const float * up, uint16_t * product) {
    const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < n) {
        product[i] = swiglu(gate[i], up[i]);
    }
}

template<int width, bool paired = false>
__global__ void quantize_groups(const uint16_t * input, ffn_projection first, ffn_projection up) {
    const int group = (blockIdx.x*blockDim.x + threadIdx.x)/32;
    if (group >= width/512) {
        return;
    }
    const auto p = paired && blockIdx.y ? up : first;
    const int lane = threadIdx.x%32, base = group*512;
    float v[16];
    hadamard_warp(input+base, p.w.signs+base, v);
    float energy = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float h = __bfloat162float(__float2bfloat16_rn(v[j]*0x1.6a09e6p-5f));
        v[j] = h*load_bf16(p.w.scale_in[base+32*j+lane]);
        energy = __fmaf_rn(v[j], v[j], energy);
    }
    for (int off = 16; off; off /= 2) {
        energy += __shfl_down_sync(0xffffffff, energy, off);
    }
    energy = __shfl_sync(0xffffffff, energy, 0);
    const float threshold = energy >= 0x1p-117f ? 6.f*__fsqrt_rn(energy/512.f) : CUDART_INF_F;
    float peak = 0;
    #pragma unroll
    for (float z : v) {
        if (fabsf(z) <= threshold) {
            peak = fmaxf(peak, fabsf(z));
        }
    }
    for (int off = 16; off; off /= 2) {
        peak = fmaxf(peak, __shfl_down_sync(0xffffffff, peak, off));
    }
    const float scale = fmaxf(__fdiv_rn(__shfl_sync(0xffffffff, peak, 0), 127.f), 1e-30f);
    const float inv = __fdiv_rn(1.f, scale);
    int count = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int col = base + 32*j + lane;
        const bool outlier = fabsf(v[j]) > threshold;
        const unsigned mask = __ballot_sync(0xffffffff, outlier);
        p.a.codes[col] = outlier ? 0 : max(-127, min(127, __float2int_rn(v[j]*inv)));
        if (outlier) {
            const int slot = group*32 + count + __popc(mask & ((1u << lane)-1));
            p.a.columns[slot] = col;
            p.a.values[slot] = v[j];
        }
        count += __popc(mask);
    }
    if (!lane) {
        p.a.scales[group] = scale;
        p.a.counts[group] = count;
    }
}

// Group scales and sparse terms are accumulated on each lane before the final half-warp or warp reduction.
template<int bits, bool paired = false>
__global__ void grouped_decode(ffn_projection first, ffn_projection up, const uint16_t * residual, uint16_t * stored) {
    constexpr int width = bits == 4 ? k : intermediate, lanes = bits == 4 ? 16 : 32;
    const int tid = blockIdx.x*blockDim.x + threadIdx.x;
    const int r = tid/(paired ? 32 : lanes), lane = tid%lanes;
    const bool upper = paired && (threadIdx.x & 16);
    const auto p = upper ? up : first;
    const int groups = width/512;
    const auto * row = p.w.packed + size_t(r)*(width/32*(bits*4+1));
    const auto * codes = reinterpret_cast<const int2 *>(p.a.codes);
    float acc = 0;
    for (int g = 0; g < groups; ++g) {
        int sum = 0;
        #pragma unroll
        for (int j = 0; j < 64/lanes; ++j) {
            const int i = g*64 + j*lanes + lane;
            const int2 w = bits == 4 ? unpack8(row, i) : unpack8_sq5(row, i);
            const int2 x = codes[i];
            sum = dot8(w, x, sum);
        }
        acc = __fmaf_rn(float(sum), p.a.scales[g], acc);
        if (lane < p.a.counts[g]) {
            const int slot = g*32+lane;
            acc = __fmaf_rn(float(weight_code<bits>(row, p.a.columns[slot])), p.a.values[slot], acc);
        }
        if (p.accum) {
            const unsigned active = __activemask();
            for (int off = lanes/2; off; off /= 2) {
                sum += __shfl_down_sync(active, sum, off, lanes);
            }
            if (!lane) {
                p.accum[r*groups+g] = sum;
            }
        }
    }
    for (int off = lanes/2; off; off /= 2) {
        acc += __shfl_down_sync(0xffffffff, acc, off, lanes);
    }
    const float scale = load_bf16(p.w.scale_out[r]);
    const float value = __fmul_rn(acc, scale);
    if (!lane && p.output) {
        p.output[r] = value;
    }
    if constexpr (paired) {
        const float up_value = __shfl_sync(0xffffffff, value, 16);
        if (threadIdx.x%32 == 0) {
            stored[r] = swiglu(value, up_value);
        }
    } else if constexpr (bits == 5) {
        if (!lane) {
            stored[r] = __bfloat16_as_ushort(__float2bfloat16_rn(__fmaf_rn(acc, scale, load_bf16(residual[r]))));
        }
    }
}

} // namespace

void shifter_sq4_gate_cuda(int rows, int tokens, const uint16_t * x, const uint8_t * packed,
        const uint16_t * signs, const uint16_t * scale_in, const uint16_t * scale_out,
        int8_t * codes, float * scales, int32_t * counts, int32_t * columns, float * values,
        int32_t * accum, float * output, uint16_t * stored, cudaStream_t stream) {
    const activations a{codes, scales, counts, columns, values};
    const result dst{accum, output, stored};
    quantize<k><<<tokens,256,0,stream>>>(x, signs, scale_in, a);
    const int tiled = tokens/16*16;
    const int full = tokens/128*128;
    if (full) {
        prefill_128<<<dim3((rows+127)/128, full/128),256,0,stream>>>(rows, packed, scale_out, a, dst);
    }
    if (tiled > full) {
        prefill<<<dim3((rows+63)/64, (tiled-full+31)/32),128,0,stream>>>(rows, full, tiled, packed, scale_out, a, dst);
    }
    if (tokens > tiled) {
        decode<<<dim3((rows+7)/8, tokens-tiled),256,0,stream>>>(rows, tiled, packed, scale_out, a, dst);
    }
}

void shifter_ffn_gate_up_cuda(int tokens, const uint16_t * input, shifter_ffn_weight gate,
        shifter_ffn_weight up, shifter_ffn_a8 gate_a8, shifter_ffn_a8 up_a8,
        uint16_t * product, bool paired, shifter_ffn_trace trace, cudaStream_t stream) {
    const ffn_projection first{gate, gate_a8, trace.gate_accum, trace.gate};
    const ffn_projection second{up, up_a8, trace.up_accum, trace.up};
    if (paired) {
        quantize<k,true><<<dim3(tokens,2),256,0,stream>>>(input, gate.signs, gate.scale_in, gate_a8,
                                                          up.signs, up.scale_in, up_a8);
        ffn_project<4,true>(tokens, first, second, nullptr, product, stream);
    } else {
        quantize<k><<<tokens,256,0,stream>>>(input, gate.signs, gate.scale_in, gate_a8);
        ffn_project<4>(tokens, first, {}, nullptr, nullptr, stream);
        quantize<k><<<tokens,256,0,stream>>>(input, up.signs, up.scale_in, up_a8);
        ffn_project<4>(tokens, second, {}, nullptr, nullptr, stream);
        const size_t n = size_t(tokens)*intermediate;
        separate_swiglu<<<(n+255)/256,256,0,stream>>>(n, trace.gate, trace.up, product);
    }
}

void shifter_ffn_down_cuda(int tokens, const uint16_t * product, shifter_ffn_weight down,
        shifter_ffn_a8 down_a8, const uint16_t * residual, uint16_t * block,
        shifter_ffn_trace trace, cudaStream_t stream) {
    quantize<intermediate><<<tokens,256,0,stream>>>(product, down.signs, down.scale_in, down_a8);
    ffn_project<5>(tokens, {down, down_a8, trace.down_accum, trace.down}, {}, residual, block, stream);
}

void shifter_ffn_grouped_gate_up_cuda(const uint16_t * input, shifter_ffn_weight gate, shifter_ffn_weight up,
        shifter_ffn_a8 gate_a8, shifter_ffn_a8 up_a8, uint16_t * product, bool paired,
        shifter_ffn_trace trace, cudaStream_t stream) {
    const ffn_projection first{gate, gate_a8, trace.gate_accum, trace.gate};
    const ffn_projection second{up, up_a8, trace.up_accum, trace.up};
    constexpr int prep_blocks = (k/512+3)/4;
    if (paired) {
        quantize_groups<k,true><<<dim3(prep_blocks,2),128,0,stream>>>(input, first, second);
        grouped_decode<4,true><<<intermediate/4,128,0,stream>>>(first, second, nullptr, product);
    } else {
        quantize_groups<k><<<prep_blocks,128,0,stream>>>(input, first, {});
        grouped_decode<4><<<intermediate/8,128,0,stream>>>(first, {}, nullptr, nullptr);
        quantize_groups<k><<<prep_blocks,128,0,stream>>>(input, second, {});
        grouped_decode<4><<<intermediate/8,128,0,stream>>>(second, {}, nullptr, nullptr);
        separate_swiglu<<<intermediate/256,256,0,stream>>>(intermediate, trace.gate, trace.up, product);
    }
}

void shifter_ffn_grouped_down_cuda(const uint16_t * product, shifter_ffn_weight down, shifter_ffn_a8 down_a8,
        const uint16_t * residual, uint16_t * block, shifter_ffn_trace trace, cudaStream_t stream) {
    const ffn_projection projection{down, down_a8, trace.down_accum, trace.down};
    quantize_groups<intermediate><<<(intermediate/512+3)/4,128,0,stream>>>(product, projection, {});
    grouped_decode<5><<<k/4,128,0,stream>>>(projection, {}, residual, block);
}
