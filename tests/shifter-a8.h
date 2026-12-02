#pragma once

#include "ggml.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace shifter_a8 {

struct token {
    std::vector<int8_t> codes;
    std::vector<int32_t> columns;
    std::vector<float> values;
    float scale;
};

inline float bf16(float x) {
    return ggml_bf16_to_fp32(ggml_fp32_to_bf16(x));
}

inline token prepare(const float * x, const float * signs, const float * scale_in, size_t k,
                     std::vector<float> * before_quantization = nullptr) {
    if (k != 5120) {
        throw std::invalid_argument("expected K=5120 for the protected SQ4 gate");
    }
    std::vector<float> z(k);
    // Reproduce the 256-thread energy reduction even at an outlier threshold tie.
    std::array<float, 256> energy{};
    for (size_t base = 0; base < k; base += 512) {
        float * h = z.data() + base;
        for (int i = 0; i < 512; ++i) {
            h[i] = bf16(x[base+i])*signs[base+i];
        }
        for (int stride = 1; stride < 512; stride *= 2) {
            for (int j = 0; j < 512; j += 2*stride) {
                for (int i = j; i < j+stride; ++i) {
                    const float a = h[i], b = h[i+stride];
                    h[i] = a + b;
                    h[i+stride] = a - b;
                }
            }
        }
        for (size_t i = 0; i < 512; ++i) {
            h[i] = bf16(h[i]*(1.f/std::sqrt(512.f)))*scale_in[base+i];
            if (!std::isfinite(h[i])) {
                throw std::invalid_argument("nonfinite rotated activation");
            }
            float & sum = energy[i % 256];
            sum = std::fma(h[i], h[i], sum);
        }
    }
    float total = 0;
    for (size_t warp = 0; warp < energy.size(); warp += 32) {
        for (int offset = 16; offset; offset /= 2) {
            for (int lane = 0; lane < offset; ++lane) {
                energy[warp+lane] += energy[warp+lane+offset];
            }
        }
        total += energy[warp];
    }
    float threshold = total >= 0x1p-117f ? 6.f*std::sqrt(total/k) : INFINITY;
    token a;
    for (;;) {
        a.columns.clear();
        a.values.clear();
        float peak = 0;
        for (size_t i = 0; i < k; ++i) {
            if (std::abs(z[i]) > threshold) {
                a.columns.push_back(int32_t(i));
                a.values.push_back(z[i]);
            } else {
                peak = std::max(peak, std::abs(z[i]));
            }
        }
        if (a.columns.size() <= 32) {
            a.scale = std::max(peak/127.f, 1e-30f);
            break;
        }
        threshold *= 2;
    }
    a.codes.resize(k);
    const float inv = 1.f/a.scale;
    for (size_t i = 0; i < k; ++i) {
        a.codes[i] = std::abs(z[i]) > threshold ? 0 : int8_t(std::clamp(std::nearbyint(z[i]*inv), -127.f, 127.f));
    }
    if (before_quantization) {
        before_quantization->swap(z);
    }
    return a;
}

struct product {
    int32_t accum;
    float output;
};

inline product project_row(const token & a, const int8_t * w, float scale_out) {
    int32_t accum = 0;
    for (size_t i = 0; i < a.codes.size(); ++i) {
        accum += int(w[i])*int(a.codes[i]);
    }
    float correction = 0;
    for (size_t j = 0; j < a.columns.size(); ++j) {
        correction = std::fma(float(w[a.columns[j]]), a.values[j], correction);
    }
    // The BLAS epilogue rounds the dense product before adding the correction.
    const volatile float dense = float(accum)*a.scale;
    return {accum, (dense + correction)*scale_out};
}

} // namespace shifter_a8
