// Optional fixture generator. Build against the pinned Shifter headers, outside the normal test build.
#include <cuda_runtime.h>
#include "shifter_quant/cuda/packed_a8_protection.cuh"
#include "shifter_quant/cuda/packed_a8.cuh"
#include "shifter_quant/cuda/packed_blas.cuh"
#include "shifter_quant/cuda/token_major_mma_epilogue.cuh"
#include "shifter_quant/cuda/a1s1_grouped_a8.cuh"
#include "shifter_quant/cuda/packed_a16.cuh"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace shifter_native::ops::detail;

static void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

template<class T>
struct device_array {
    T * data = nullptr;
    size_t count;
    explicit device_array(size_t n) : count(n) { check_cuda(cudaMalloc(&data, count*sizeof(T))); }
    ~device_array() { cudaFree(data); }
    device_array(const device_array &) = delete;
    void upload(const void * src) { check_cuda(cudaMemcpy(data, src, count*sizeof(T), cudaMemcpyHostToDevice)); }
    void download(void * dst) { check_cuda(cudaMemcpy(dst, data, count*sizeof(T), cudaMemcpyDeviceToHost)); }
};

struct blas_handle {
    cublasHandle_t handle;
    blas_handle() { packed_blas::check(cublasCreate(&handle)); }
    ~blas_handle() { cublasDestroy(handle); }
};

struct cuda_event {
    cudaEvent_t event;
    cuda_event() { check_cuda(cudaEventCreate(&event)); }
    ~cuda_event() { cudaEventDestroy(event); }
    cuda_event(const cuda_event &) = delete;
};

struct trace_output {
    float * fp32;
    LinearBf16Output bf16;
    __device__ void store(int row, int token, float value) const {
        fp32[size_t(token)*bf16.rows + row] = value;
        bf16.store(row, token, value);
    }
};

#ifdef _WIN32
#define SQ4_EXPORT __declspec(dllexport)
#else
#define SQ4_EXPORT __attribute__((visibility("default")))
#endif

// Single-domain expanded-weight path. All pointers in this interface are host pointers.
extern "C" SQ4_EXPORT int shifter_gate_reference_bench(
        int rows, int tokens, const float * x, const int8_t * w, const float * si, const float * so,
        const float * signs, int8_t * codes, float * scales, int * counts, int * cols, float * values,
        int32_t * accum, float * output, uint16_t * stored, float * median_ms) {
    try {
        constexpr int k = 5120;
        if (rows <= 0 || rows > 17408 || rows % 128 || tokens <= 0 || tokens > INT_MAX/rows) {
            throw std::invalid_argument("expected complete 128-row panels and a positive token count");
        }
        const size_t nx = size_t(tokens)*k, ny = size_t(tokens)*rows;
        device_array<__nv_bfloat16> dx(nx), ds(size_t(rows/128)*(128+k)), dsigns(k), dbf16(ny);
        device_array<int8_t> dw(size_t(rows)*k), dcodes(nx);
        device_array<int> dcols(size_t(tokens)*32), dcounts(tokens), daccum(ny);
        device_array<float> dvalues(size_t(tokens)*32), dscales(tokens), dy(ny);
        device_array<unsigned char> scratch(4*1024*1024);
        std::vector<__nv_bfloat16> input(x, x+nx), sign_words(signs, signs+k), panel_scales(ds.count);
        for (int base = 0; base < rows; base += 128) {
            auto at = panel_scales.begin() + size_t(base/128)*(128+k);
            std::copy_n(so + base, 128, at);
            std::copy_n(si, k, at+128);
        }
        dx.upload(input.data());
        dsigns.upload(sign_words.data());
        ds.upload(panel_scales.data());
        dw.upload(w);
        check_cuda(cudaMemset(dcols.data, 0xff, dcols.count*sizeof(int)));
        check_cuda(cudaMemset(dvalues.data, 0, dvalues.count*sizeof(float)));

        PquantOperands p{dx.data, nullptr, reinterpret_cast<unsigned char *>(dw.data), nullptr,
                         ds.data, rows, k, tokens};
        PquantDomains domains{};
        PquantA8Workspace a{dcodes.data, dscales.data};
        a.outliers = {dcols.data, dvalues.data, dcounts.data};
        a.accum = daccum.data;
        a.blas_workspace = scratch.data;
        blas_handle blas;
        packed_blas::begin_s8(blas.handle, p, a, nullptr);
        const auto run_gate = [&](auto destination) {
            quantize_a8_outliers<k,false,true><<<tokens,256,sizeof(OutlierShared<k,true>)>>>(
                    p, a, domains, nullptr, dsigns.data);
            check_cuda(cudaGetLastError());
            // Presets are disabled for the isolated gate. s8_product uses the author's INT32 GEMM.
            packed_blas::s8_product(blas.handle, false, []() -> packed_blas::LtResources {
                throw std::runtime_error("unexpected tuned GEMM route");
            }, p, a, domains, nullptr);
            pquant_s8_blas_finish<false,true,false><<<(ny+1023)/1024,256>>>(
                    p, a, domains, destination, LinearIdentityEpilogue{});
            check_cuda(cudaGetLastError());
        };
        LinearBf16Output bf16{dbf16.data, rows};
        if (median_ms) {
            cuda_event start, stop;
            std::array<float, 20> samples;
            for (int i = 0; i < 5; ++i) {
                run_gate(bf16);
            }
            for (float & ms : samples) {
                check_cuda(cudaEventRecord(start.event));
                run_gate(bf16);
                check_cuda(cudaEventRecord(stop.event));
                check_cuda(cudaEventSynchronize(stop.event));
                check_cuda(cudaEventElapsedTime(&ms, start.event, stop.event));
            }
            std::sort(samples.begin(), samples.end());
            *median_ms = (samples[9] + samples[10])*0.5f;
            dbf16.download(stored);
        }

        run_gate(trace_output{dy.data, bf16});
        if (!median_ms) {
            dbf16.download(stored);
        }
        dcodes.download(codes);
        dscales.download(scales);
        dcounts.download(counts);
        dcols.download(cols);
        dvalues.download(values);
        daccum.download(accum);
        dy.download(output);
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "Shifter oracle: %s\n", e.what());
        return 1;
    }
}

extern "C" SQ4_EXPORT int shifter_gate_reference(
        int rows, int tokens, const float * x, const int8_t * w, const float * si, const float * so,
        const float * signs, int8_t * codes, float * scales, int * counts, int * cols, float * values,
        int32_t * accum, float * output, uint16_t * stored) {
    return shifter_gate_reference_bench(rows, tokens, x, w, si, so, signs, codes, scales, counts, cols,
                                        values, accum, output, stored, nullptr);
}

struct trace_pair {
    float * branches;
    int rows;
    __device__ void apply_pair(LinearBf16Output output, int row, int token, float gate, float up) const {
        const size_t at = size_t(token)*rows + row;
        branches[at] = gate;
        branches[at + rows/2] = up;
        output.store(row, token, SwiGluTokenMajorMmaEpilogue{}.apply_pair(row, token, gate, up));
    }
};

struct gate_up_rows {
    static constexpr bool kPaired = true;
    __device__ int weight_row(int row, int branch, int rows) const { return row + branch*(rows/2); }
};

// The gate and up bank shares H512 signs and has two input-scale domains.
extern "C" SQ4_EXPORT int shifter_ffn_reference(
        int paired, int tokens, int grouped, const float * x, const int8_t * weights, const float * si, const float * so,
        const float * signs, const float * residual, int8_t * codes, float * scales, int * counts, int * cols,
        float * values, int32_t * accum, float * branches, uint16_t * stored, uint16_t * down_stored) {
    try {
        if ((paired != 0 && paired != 1) || (tokens != 1 && tokens != 128) || (grouped && tokens != 1)) {
            throw std::invalid_argument("expected a block-0 gate/up or down projection at T=1 or T=128");
        }
        const int n = paired ? 34816 : 5120, k = paired ? 5120 : 17408;
        const PquantDomains domains = paired ? PquantDomains{2, {0, 17408}} : PquantDomains{};
        const size_t nx = size_t(tokens)*k, ny = size_t(tokens)*n;
        const size_t groups = size_t(domains.count)*tokens*(grouped ? k/512 : 1);
        const size_t cells = size_t(n)*k, base_bytes = cells*(paired ? 4 : 5)/8;
        device_array<__nv_bfloat16> dx(nx), dsigns(k), ds(size_t(n/128)*(128+k)), dst(ny/domains.count);
        device_array<int8_t> dw(grouped ? base_bytes + cells/32 : cells), dcodes(nx*domains.count);
        device_array<int> dcounts(groups), dcols(groups*32), daccum(ny);
        device_array<float> dscales(groups), dvalues(groups*32), dbranches(ny);
        device_array<unsigned char> scratch(4*1024*1024);
        std::vector<__nv_bfloat16> panel_scales(ds.count);
        for (int base = 0; base < n; base += 128) {
            auto at = panel_scales.begin() + size_t(base/128)*(128+k);
            std::copy_n(so + base, 128, at);
            std::copy_n(si + domains.index(base)*k, k, at + 128);
        }
        ds.upload(panel_scales.data());
        dx.upload(std::vector<__nv_bfloat16>(x, x+nx).data());
        dsigns.upload(std::vector<__nv_bfloat16>(signs, signs+k).data());
        dw.upload(weights);
        check_cuda(cudaMemset(dcols.data, 0xff, dcols.count*sizeof(int)));
        check_cuda(cudaMemset(dvalues.data, 0, dvalues.count*sizeof(float)));
        auto * bytes = reinterpret_cast<unsigned char *>(dw.data);
        PquantOperands p{dx.data, nullptr, bytes, grouped ? bytes + base_bytes : nullptr, ds.data, n, k, tokens};
        PquantA8Workspace a{dcodes.data, dscales.data};
        a.outliers = {dcols.data, dvalues.data, dcounts.data};
        a.accum = daccum.data;
        a.blas_workspace = scratch.data;
        const dim3 grid(tokens, domains.count);
        if (grouped) {
            quantize_a1s1_warp_a8<4><<<(groups+3)/4,128>>>(p, a, domains, dsigns.data);
        } else {
            if (paired) {
                quantize_a8_outliers<5120,false,true><<<grid,256,sizeof(OutlierShared<5120,true>)>>>(p, a, domains, nullptr, dsigns.data);
            } else {
                quantize_a8_outliers<17408,false,true><<<grid,256,sizeof(OutlierShared<17408,true>)>>>(p, a, domains, nullptr, dsigns.data);
            }
            check_cuda(cudaGetLastError());
            blas_handle blas;
            packed_blas::begin_s8(blas.handle, p, a, nullptr);
            packed_blas::s8_product(blas.handle, false, []() -> packed_blas::LtResources {
                throw std::runtime_error("unexpected tuned GEMM route");
            }, p, a, domains, nullptr);
        }
        check_cuda(cudaGetLastError());
        LinearBf16Output bf16{dst.data, n/domains.count};
        const unsigned int blocks = static_cast<unsigned int>((dst.count + 1023)/1024);
        if (paired) {
            trace_pair ep{dbranches.data, n};
            if (grouped) {
                a1s1_grouped_halfwarp<4,1,1><<<n/8,128>>>(p, a, domains, bf16, ep, gate_up_rows{});
            } else {
                pquant_s8_blas_finish<true,true,false><<<blocks,256>>>(p, a, domains, bf16, ep);
            }
        } else {
            auto finish = [&](auto out, auto ep) {
                if (grouped) {
                    a1s1_grouped_a8_gemv<5,1,2,2,decltype(out),decltype(ep),PquantIdentityRows,4,true,1,512,false,17408>
                        <<<n/8,128>>>(p, a, domains, out, ep, PquantIdentityRows{});
                } else {
                    pquant_s8_blas_finish<false,true,false><<<blocks,256>>>(p, a, domains, out, ep);
                }
            };
            finish(trace_output{dbranches.data, bf16}, LinearIdentityEpilogue{});
            check_cuda(cudaGetLastError());
            if (down_stored) {
                dst.download(down_stored);
            }
            dst.upload(std::vector<__nv_bfloat16>(residual, residual+ny).data());
            finish(bf16, LinearResidualAddEpilogue{{dst.data, n}});
        }
        check_cuda(cudaGetLastError());
        dst.download(stored);
        dcodes.download(codes);
        dscales.download(scales);
        dcounts.download(counts);
        dcols.download(cols);
        dvalues.download(values);
        if (!grouped) {
            daccum.download(accum);
        }
        dbranches.download(branches);
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "Shifter FFN oracle: %s\n", e.what());
        return 1;
    }
}
