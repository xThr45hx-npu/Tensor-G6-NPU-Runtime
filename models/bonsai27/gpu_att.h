// gpu_att: attention prep / post for bonsai_npu on the G6 GPU (PowerVR, OpenCL 3.0), reading and writing the NPU's dma-bufs
// in place (cl_arm_import_memory_dma_buf, no copies). Pre: q / k RMSNorm, RoPE (first NROT dims), 256-point random-sign
// Hadamard rotation, q scale -> the attention program's Q buffer; k / v MSE-searched per-row int4 -> the KV cache segment
// buffers. Post: inverse rotation * sigmoid(gate) -> the next layer program's input (padding rows = copies of row nb-1).
// Same math and operation order as attention_npu() in bonsai_npu.c (reductions differ in order -> not bit-exact).
#pragma once
#include <stddef.h>

int gatt_init(const float *hs, int ahd, int nrot, int qh, int kvh, int gq);   // 0 = ok; dlopens /vendor libOpenCL
void *gatt_import(int fd, size_t n);                           // a dma-buf as a GPU buffer (same memory)
void *gatt_buffer(const void *data, size_t n);                 // a GPU-only buffer, filled from data
void gatt_write(void *buf, const void *data, size_t n);        // blocking upload (small tables)
// rows t < nb of Y [maxb][ny]: q heads -> Q (rows t >= nb of the maxb x qh query rows are zeroed); k / v of rows t0 <= t < t1
// -> cache row srow0 + (t - t0) of kc/vc (int4 codes, AHD/2 B per row) and ks/vs (f32 scale) for kv head g = 0..kvh-1.
// rc = [maxb][nrot/2][2] (cos, sin) per row. R = maxb * gq (query rows per kv head in the Q layout).
int gatt_pre(void *Y, int ny, void *qn, void *kn, void *rc, int nb, int T, void *Q, int t0, int t1, int srow0,
             void *const kc[], void *const vc[], void *const ks[], void *const vs[], float eps);
// O row t (t < maxb, source row min(t, nb-1)) = hunrot(AO row) * sigmoid(gate from Y)
int gatt_post(void *AO, void *Y, int ny, int nb, int T, void *O, int no, int orows);   // writes orows rows of O
int gatt_finish(void);                                         // wait for the queue
const char *gatt_device(void);
