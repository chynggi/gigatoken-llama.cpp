#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

// All pointers are device pointers. Each packed row has 160 SQ4 blocks of 17 bytes.
// x and codes are [tokens, 5120]. signs and scale_in have 5120 entries, scale_out has rows.
// scales and counts have one entry per token. Only the first count slots of columns and values [tokens, 32] are valid.
// stored is BF16 [tokens, rows]. accum and output have the same shape and can be null.
void shifter_sq4_gate_cuda(int rows, int tokens, const uint16_t * x, const uint8_t * packed,
        const uint16_t * signs, const uint16_t * scale_in, const uint16_t * scale_out,
        int8_t * codes, float * scales, int32_t * counts, int32_t * columns, float * values,
        int32_t * accum, float * output, uint16_t * stored, cudaStream_t stream);

struct shifter_ffn_weight {
    const uint8_t * packed;
    const uint16_t * signs;
    const uint16_t * scale_in;
    const uint16_t * scale_out;
};

struct shifter_ffn_a8 {
    int8_t * codes;   // [tokens, input width]
    float * scales;  // [tokens]
    int32_t * counts;
    int32_t * columns; // [tokens, 32], valid up to counts[token]
    float * values;
};

// Optional device outputs in token-major order. The separate mode needs gate and up FP32 scratch.
struct shifter_ffn_trace {
    int32_t * gate_accum;
    int32_t * up_accum;
    float * gate;
    float * up;
    int32_t * down_accum;
    float * down;
};

// Input is the BF16 normalized FFN input [tokens, 5120]. Product is BF16 [tokens, 17408].
void shifter_ffn_gate_up_cuda(int tokens, const uint16_t * input, shifter_ffn_weight gate,
        shifter_ffn_weight up, shifter_ffn_a8 gate_a8, shifter_ffn_a8 up_a8,
        uint16_t * product, bool paired, shifter_ffn_trace trace, cudaStream_t stream);

// Residual and block output are BF16 [tokens, 5120] and may alias.
void shifter_ffn_down_cuda(int tokens, const uint16_t * product, shifter_ffn_weight down,
        shifter_ffn_a8 down_a8, const uint16_t * residual, uint16_t * block,
        shifter_ffn_trace trace, cudaStream_t stream);

// Default packed decode for one token. Each H512 group has one scale, one count and 32 sparse slots.
// Optional INT32 diagnostics use [rows, input width/512]. The FP32 diagnostics have one element per row.
void shifter_ffn_grouped_gate_up_cuda(const uint16_t * input, shifter_ffn_weight gate, shifter_ffn_weight up,
        shifter_ffn_a8 gate_a8, shifter_ffn_a8 up_a8, uint16_t * product, bool paired,
        shifter_ffn_trace trace, cudaStream_t stream);

void shifter_ffn_grouped_down_cuda(const uint16_t * product, shifter_ffn_weight down, shifter_ffn_a8 down_a8,
        const uint16_t * residual, uint16_t * block, shifter_ffn_trace trace, cudaStream_t stream);
