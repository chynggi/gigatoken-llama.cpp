#pragma once

// OasisKV (API v7) bridge for ggml-metal on Apple Silicon (unified memory only).
// The backend-neutral API lives in ggml/include/ggml-oasiskv.h; the standalone Metal core in
// oasiskv_ggml_metal.{h,mm} + oasiskv_metal.metal (copied in by apply_llamacpp_wiring.py).
//
// Execution model: a graph that contains OasisKV custom ops is encoded sequentially into ONE
// retained-reference command buffer (ggml_metal_graph_compute). For each OasisKV node the
// active ggml compute encoder is ended, the core encodes its own serial compute encoder on the
// same command buffer, and a fresh ggml encoder is opened for the following nodes.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-metal-device.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_oasiskv_api;

// --- implemented in oasiskv.mm -------------------------------------------------------------

// true if `op` is an OasisKV custom op owned by the Metal API table
bool ggml_metal_oasiskv_is_op(const struct ggml_tensor * op);

// true if `op` is an OasisKV custom op owned by the Metal API table and bound to `dev`
bool ggml_metal_oasiskv_supports_op(ggml_metal_device_t dev, const struct ggml_tensor * op);

// true if any node of `gf` is a Metal OasisKV op (forces the sequential single-command-buffer path)
bool ggml_metal_oasiskv_graph_has_ops(const struct ggml_cgraph * gf);

// encode one OasisKV node into `cmd_buf` (id<MTLCommandBuffer>); no ggml encoder may be active.
// Records `cmd_buf` on the node's pool fence: host-side state edits on that pool (reset /
// truncate / copy / export / import / scratch growth / destroy) wait for it. Returns false
// (after logging) on an operand or core failure; the caller must then not commit `cmd_buf`.
bool ggml_metal_oasiskv_compute(ggml_metal_device_t dev, ggml_metal_cmd_buf_t cmd_buf, struct ggml_tensor * node);

// `cmd_buf` finished successfully on the GPU: unblock waiters and drop it from every pool fence
void ggml_metal_oasiskv_graph_completed(ggml_metal_cmd_buf_t cmd_buf);

// `cmd_buf` failed (encode error, abort, or GPU execution error): unblock waiters, drop it from
// every pool fence, and poison every touched pool until reset_all or destroy
void ggml_metal_oasiskv_graph_discarded(ggml_metal_cmd_buf_t cmd_buf);

// dynamic API table exported via ggml_backend_reg_get_proc_address("ggml_backend_oasiskv_get_api")
const struct ggml_oasiskv_api * ggml_metal_oasiskv_get_api(void);

// --- implemented in ggml-metal.cpp ---------------------------------------------------------

// Metal device index of `dev`, or -1 if `dev` is not a Metal device or cannot run OasisKV
// (requires unified memory with shared ggml-metal buffers)
int ggml_backend_metal_oasiskv_dev_get_index(ggml_backend_dev_t dev);

// ggml-metal device context for a Metal device index (NULL if out of range)
ggml_metal_device_t ggml_backend_metal_oasiskv_device(int device_id);

// (id<MTLBuffer>, byte offset) holding `t`'s data; false if `t` is not in a shared ggml-metal buffer
bool ggml_backend_metal_oasiskv_tensor_buffer_id(const struct ggml_tensor * t, struct ggml_metal_buffer_id * out);

// Wrap [offs, offs + size) of an existing shared id<MTLBuffer> as a ggml_backend_buffer_t.
// The buffer holds its own retain on `mtl_buffer`; freeing it never frees the caller's memory.
ggml_backend_buffer_t ggml_backend_metal_oasiskv_wrap(int device_id, void * mtl_buffer, size_t offs, size_t size);

#ifdef __cplusplus
}
#endif
