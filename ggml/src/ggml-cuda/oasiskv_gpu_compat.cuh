#pragma once

// ============================================================================
// oasiskv_gpu_compat.cuh — CUDA / ROCm-HIP portability layer for OasisKV kernels
// ============================================================================
// Included by oasiskv_ggml_cuda.cu, ggml-cuda/oasiskv.cu and test_oasiskv_ggml.cu in
// place of raw <cuda_*.h> headers. Three compile contexts are supported:
//   1. nvcc / clang-CUDA                         -> plain CUDA headers, CUDA intrinsics unchanged.
//   2. ggml-hip build (GGML_USE_HIP)             -> oasiskv.cu already has vendors/hip.h via
//      common.cuh; oasiskv_ggml_cuda.cu does not. Every mapping below is #ifndef-guarded and
//      spelled exactly like vendors/hip.h, so both translation units agree on every type.
//   3. standalone hipcc (Makefile `hip` target)  -> same mappings, no ggml headers at all.
//
// Warp model: every OasisKV kernel uses 32-lane *logical* warps (warp_id = tid >> 5,
// lane = tid & 31) and 256-thread blocks. On wave64 CDNA (gfx90a / gfx942) one hardware
// wavefront holds logical warps 2k and 2k+1 in its low / high half. The oasis_*_32 helpers
// below therefore always operate on a 32-lane segment (width = 32), which is bit-exact with
// CUDA on NVIDIA, and correct on both wave32 RDNA (gfx1100 / gfx1151 / gfx1201) and wave64 CDNA.
// HIP uses the non-_sync builtins on purpose: AMD has no independent thread scheduling, and the
// _sync forms require 64-bit masks (static_assert since ROCm 6.2), serialize per distinct mask,
// and trap in non-NDEBUG builds when a full mask is used inside a half-wave branch.
// Never launch an OasisKV kernel with a block size that is not a multiple of 64.
// ============================================================================

#if defined(__HIP_PLATFORM_AMD__) || defined(GGML_USE_HIP)
#define OASIS_HIP 1
#else
#define OASIS_HIP 0
#endif

#include <cstdint>
#include <cstring>

#if OASIS_HIP

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

// ---- BF16 -------------------------------------------------------------------
// vendors/hip.h only provides `nv_bfloat16` (no leading underscores) as a typedef of
// __hip_bfloat16. Use our own name so we never collide with it (or with hip_bfloat16,
// the unrelated class in <hip/hip_bfloat16.h>).
typedef __hip_bfloat16  oasis_bf16;
typedef __hip_bfloat162 oasis_bf162;

// ---- Runtime API maps (spelled exactly like vendors/hip.h) -------------------
// Types
#ifndef cudaError_t
#define cudaError_t hipError_t
#endif
#ifndef cudaStream_t
#define cudaStream_t hipStream_t
#endif
#ifndef cudaEvent_t
#define cudaEvent_t hipEvent_t
#endif
#ifndef cudaDeviceProp
#define cudaDeviceProp hipDeviceProp_t
#endif
#ifndef cudaGraph_t
#define cudaGraph_t hipGraph_t
#endif
#ifndef cudaGraphExec_t
#define cudaGraphExec_t hipGraphExec_t
#endif
// Constants
#ifndef cudaSuccess
#define cudaSuccess hipSuccess
#endif
#ifndef cudaMemcpyDeviceToDevice
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#endif
#ifndef cudaMemcpyDeviceToHost
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#endif
#ifndef cudaMemcpyHostToDevice
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#endif
#ifndef cudaStreamNonBlocking
#define cudaStreamNonBlocking hipStreamNonBlocking
#endif
#ifndef cudaEventDisableTiming
#define cudaEventDisableTiming hipEventDisableTiming
#endif
#ifndef cudaHostAllocMapped
#define cudaHostAllocMapped hipHostMallocMapped
#endif
#ifndef cudaStreamCaptureModeRelaxed
#define cudaStreamCaptureModeRelaxed hipStreamCaptureModeRelaxed
#endif
// Functions
#ifndef cudaDeviceSynchronize
#define cudaDeviceSynchronize hipDeviceSynchronize
#endif
#ifndef cudaEventCreateWithFlags
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#endif
#ifndef cudaEventDestroy
#define cudaEventDestroy hipEventDestroy
#endif
#ifndef cudaEventRecord
#define cudaEventRecord hipEventRecord
#endif
#ifndef cudaEventSynchronize
#define cudaEventSynchronize hipEventSynchronize
#endif
#ifndef cudaFree
#define cudaFree hipFree
#endif
#ifndef cudaFreeHost
#define cudaFreeHost hipHostFree
#endif
#ifndef cudaGetDevice
#define cudaGetDevice hipGetDevice
#endif
#ifndef cudaGetDeviceCount
#define cudaGetDeviceCount hipGetDeviceCount
#endif
#ifndef cudaGetDeviceProperties
#define cudaGetDeviceProperties hipGetDeviceProperties
#endif
#ifndef cudaGetErrorString
#define cudaGetErrorString hipGetErrorString
#endif
#ifndef cudaGetLastError
#define cudaGetLastError hipGetLastError
#endif
#ifndef cudaHostAlloc
#define cudaHostAlloc hipHostMalloc
#endif
#ifndef cudaHostGetDevicePointer
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#endif
#ifndef cudaLaunchHostFunc
#define cudaLaunchHostFunc hipLaunchHostFunc
#endif
#ifndef cudaMalloc
#define cudaMalloc hipMalloc
#endif
#ifndef cudaMemcpy
#define cudaMemcpy hipMemcpy
#endif
#ifndef cudaMemcpyAsync
#define cudaMemcpyAsync hipMemcpyAsync
#endif
#ifndef cudaMemcpy2DAsync
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#endif
#ifndef cudaMemset
#define cudaMemset hipMemset
#endif
#ifndef cudaMemsetAsync
#define cudaMemsetAsync hipMemsetAsync
#endif
#ifndef cudaSetDevice
#define cudaSetDevice hipSetDevice
#endif
#ifndef cudaStreamCreateWithFlags
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#endif
#ifndef cudaStreamDestroy
#define cudaStreamDestroy hipStreamDestroy
#endif
#ifndef cudaStreamSynchronize
#define cudaStreamSynchronize hipStreamSynchronize
#endif
#ifndef cudaStreamWaitEvent
#define cudaStreamWaitEvent hipStreamWaitEvent
#endif
#ifndef cudaStreamBeginCapture
#define cudaStreamBeginCapture hipStreamBeginCapture
#endif
#ifndef cudaStreamEndCapture
#define cudaStreamEndCapture hipStreamEndCapture
#endif
#ifndef cudaGraphInstantiate
#define cudaGraphInstantiate hipGraphInstantiate
#endif
#ifndef cudaGraphLaunch
#define cudaGraphLaunch hipGraphLaunch
#endif
#ifndef cudaGraphDestroy
#define cudaGraphDestroy hipGraphDestroy
#endif
#ifndef cudaGraphExecDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#endif

// Symbols vendors/hip.h does not map at all (needed in every HIP context).
#ifndef cudaStreamCaptureStatus
#define cudaStreamCaptureStatus hipStreamCaptureStatus
#endif
#ifndef cudaStreamCaptureStatusNone
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#endif
#ifndef cudaStreamCaptureStatusActive
#define cudaStreamCaptureStatusActive hipStreamCaptureStatusActive
#endif
#ifndef cudaStreamIsCapturing
#define cudaStreamIsCapturing hipStreamIsCapturing
#endif
#ifndef cudaStreamCaptureModeThreadLocal
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#endif
#ifndef cudaHostAllocDefault
#define cudaHostAllocDefault hipHostMallocDefault
#endif
#ifndef cudaMemcpy2D
#define cudaMemcpy2D hipMemcpy2D
#endif
#ifndef cudaEventCreate
#define cudaEventCreate hipEventCreate
#endif
#ifndef cudaEventElapsedTime
#define cudaEventElapsedTime hipEventElapsedTime
#endif
#ifndef CUDART_CB
#define CUDART_CB
#endif

// wave64: clang turns the 2nd __launch_bounds__ argument into a waves-per-EU occupancy hint,
// which can cap VGPRs and spill on CDNA. Keep only the block size until tuned per arch.
#define OASIS_LAUNCH_BOUNDS(max_threads, min_blocks) __launch_bounds__(max_threads)

#else  // CUDA

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

typedef __nv_bfloat16  oasis_bf16;
typedef __nv_bfloat162 oasis_bf162;

#define OASIS_LAUNCH_BOUNDS(max_threads, min_blocks) __launch_bounds__(max_threads, min_blocks)

#endif  // OASIS_HIP

// ---- BF16 helpers (host + device, identical semantics on both vendors) -------
// Round-to-nearest-even float -> bf16 and exact bf16 -> float.
__host__ __device__ __forceinline__ oasis_bf16 oasis_f32_to_bf16(float x) { return __float2bfloat16(x); }
__host__ __device__ __forceinline__ float      oasis_bf16_to_f32(oasis_bf16 x) { return __bfloat162float(x); }

// Raw 16-bit pattern bitcasts (memcpy: portable across __nv_bfloat16 / __hip_bfloat16 layouts).
static_assert(sizeof(oasis_bf16) == sizeof(uint16_t), "oasis_bf16 must be 16 bits");
__host__ __device__ __forceinline__ uint16_t oasis_bf16_as_u16(oasis_bf16 x) {
    uint16_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}
__host__ __device__ __forceinline__ oasis_bf16 oasis_u16_as_bf16(uint16_t u) {
    oasis_bf16 x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

// ---- 32-lane logical-warp primitives ------------------------------------------
// All lanes of the 32-lane segment must be active (same contract as CUDA's full mask).
template <typename T>
__device__ __forceinline__ T oasis_shfl_xor_32(T val, int lane_mask) {
#if OASIS_HIP
    return __shfl_xor(val, lane_mask, 32);
#else
    return __shfl_xor_sync(0xffffffffu, val, lane_mask, 32);
#endif
}

template <typename T>
__device__ __forceinline__ T oasis_shfl_down_32(T val, unsigned int delta) {
#if OASIS_HIP
    return __shfl_down(val, delta, 32);
#else
    return __shfl_down_sync(0xffffffffu, val, delta, 32);
#endif
}

template <typename T>
__device__ __forceinline__ T oasis_shfl_32(T val, int src_lane) {
#if OASIS_HIP
    return __shfl(val, src_lane, 32);
#else
    return __shfl_sync(0xffffffffu, val, src_lane, 32);
#endif
}

// Sub-segment xor shuffle over `width` lanes (power of two <= 32). Only the lanes of the
// caller's own `width`-lane group need to be active, so whole groups may diverge.
// `cuda_member_mask` is the CUDA participation mask of that group (32-bit, built from the
// hardware lane); HIP ignores it, because a 32-bit mask would be wrong for the high half of a
// wave64 and the HIP _sync forms serialize once per distinct mask.
template <typename T>
__device__ __forceinline__ T oasis_shfl_xor_width(T val, int lane_mask, int width, unsigned int cuda_member_mask) {
#if OASIS_HIP
    (void) cuda_member_mask;
    return __shfl_xor(val, lane_mask, width);
#else
    return __shfl_xor_sync(cuda_member_mask, val, lane_mask, width);
#endif
}

// Ballot over the caller's 32-lane logical warp. On wave64 the 64-bit ballot is shifted so the
// high half-wave (logical warp 2k+1) sees its own bits instead of logical warp 2k's.
__device__ __forceinline__ uint32_t oasis_ballot_32(bool pred) {
#if OASIS_HIP
    return static_cast<uint32_t>(static_cast<unsigned long long>(__ballot(pred)) >> (__lane_id() & 32u));
#else
    return __ballot_sync(0xffffffffu, pred);
#endif
}
