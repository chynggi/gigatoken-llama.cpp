#pragma once

#include "common-context.cuh"
#include "ggml-oasiskv.h"

// Non-owning CUDA buffer helper declared in ggml-cuda.cu
ggml_backend_buffer_t ggml_backend_cuda_buffer_from_ptr(int device, void * dev_ptr, size_t size);

// Resolve CUDA device id from ggml_backend_dev_t (declared in ggml-cuda.cu)
int ggml_backend_cuda_dev_get_index(ggml_backend_dev_t dev);

// Map virtual ggml CUDA device index to physical CUDA device (declared in ggml-cuda.cu)
int ggml_cuda_oasiskv_get_physical_device(int device);

// OasisKV custom op helpers called by ggml-cuda.cu
bool ggml_cuda_oasiskv_is_op(const ggml_tensor * op);
bool ggml_cuda_oasiskv_supports_op(int device, const ggml_tensor * op);
bool ggml_cuda_oasiskv_graph_compatible(const ggml_tensor * op);
void ggml_cuda_oasiskv_pre_graph_launch(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);
void ggml_cuda_oasiskv_pre_end_capture(ggml_backend_cuda_context & ctx);
void ggml_cuda_oasiskv_compute(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Dynamic API table exported via ggml_backend_cuda_reg_get_proc_address
const struct ggml_oasiskv_api * ggml_cuda_oasiskv_get_api(void);
