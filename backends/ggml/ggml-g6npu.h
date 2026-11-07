// ggml-g6npu — Google Tensor G6 NPU backend (libnpu_g6). See ggml-g6npu.cpp.
#pragma once
#include "ggml-backend.h"
#ifdef __cplusplus
extern "C" {
#endif
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_g6npu_reg(void);
GGML_BACKEND_API void ggml_backend_g6npu_stats(double * pack_ms, long * npu_calls);
#ifdef __cplusplus
}
#endif
