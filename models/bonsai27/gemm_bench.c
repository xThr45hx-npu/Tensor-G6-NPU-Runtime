// gemm_bench: Q8_0-weight GEMM on the PowerVR GPU at the Bonsai vision-encoder shapes (C[M,N] = A[M,K] x W[N,K]^T + bias).
// W in Q8_0 (blocks of 32 int8 + one fp16 scale, row-major per output row). Variants: fp32 math / fp16 math, local tiles.
// clang -O2 gemm_bench.c -o gemm_bench -L/vendor/lib64 -lOpenCL ; LD_LIBRARY_PATH=/vendor/lib64:/system/lib64 ./gemm_bench
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const char *SRC =
"#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
"/* block TM x TN per work-group, WI computes RM x RN; K step 32 = one Q8_0 block */\n"
"__kernel __attribute__((reqd_work_group_size(TX, TY, 1)))\n"
"void gemm_q8(__global const T *A, __global const char *Wq, __global const half *Ws, __global const float *bias,\n"
"             __global float *C, int M, int N, int K) {\n"
"  __local T As[32][TM + 1]; __local T Bs[32][TN + 1];\n"
"  const int tx = get_local_id(0), ty = get_local_id(1), lid = ty * TX + tx, m0 = get_group_id(1) * TM, n0 = get_group_id(0) * TN;\n"
"  ACC acc[RM][RN]; for (int i = 0; i < RM; ++i) for (int j = 0; j < RN; ++j) acc[i][j] = 0;\n"
"  for (int k0 = 0; k0 < K; k0 += 32) {\n"
"    for (int e = lid; e < TM * 32; e += TX * TY) { int r = e / 32, c = e % 32, m = m0 + r; As[c][r] = m < M ? A[(size_t)m * K + k0 + c] : (T)0; }\n"
"    for (int e = lid; e < TN * 32; e += TX * TY) { int r = e / 32, c = e % 32, n = n0 + r;\n"
"      Bs[c][r] = n < N ? (T)((float)Wq[(size_t)n * K + k0 + c] * vload_half(0, Ws + (size_t)n * (K / 32) + k0 / 32)) : (T)0; }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (int k = 0; k < 32; ++k) {\n"
"      T a[RM], b[RN];\n"
"      for (int i = 0; i < RM; ++i) a[i] = As[k][ty * RM + i];\n"
"      for (int j = 0; j < RN; ++j) b[j] = Bs[k][tx * RN + j];\n"
"      for (int i = 0; i < RM; ++i) for (int j = 0; j < RN; ++j) acc[i][j] += a[i] * b[j];\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"  }\n"
"  for (int i = 0; i < RM; ++i) for (int j = 0; j < RN; ++j) { int m = m0 + ty * RM + i, n = n0 + tx * RN + j;\n"
"    if (m < M && n < N) C[(size_t)m * N + n] = (float)acc[i][j] + bias[n]; }\n"
"}\n";

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static unsigned st = 7; static float rnd(void) { st = st * 1664525u + 1013904223u; return (st >> 8) / 16777216.0f - 0.5f; }
static uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t u; memcpy(&u, &h, 2); return u; }

int main(void) {
  cl_platform_id p; cl_device_id d; cl_int e; clGetPlatformIDs(1, &p, NULL); clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &d, NULL);
  cl_context c = clCreateContext(NULL, 1, &d, NULL, NULL, &e); cl_command_queue q = clCreateCommandQueueWithProperties(c, d, NULL, &e);
  const int shapes[][3] = { { 2304, 3456, 1152 }, { 2304, 4304, 1152 }, { 2304, 1152, 4304 }, { 576, 5120, 4608 } };   // qkv, ffn_up, ffn_down, merger
  const char *names[] = { "qkv", "ffn_up", "ffn_down", "merger" };
  struct { const char *t, *acc; int tx, ty, rm, rn; } V[] = {
    { "float", "float", 16, 16, 4, 4 }, { "half", "float", 16, 16, 4, 4 }, { "half", "half", 16, 16, 4, 4 },
    { "float", "float", 16, 8, 8, 4 }, { "half", "half", 16, 8, 8, 4 }, { "half", "half", 8, 8, 8, 8 } };
  for (int v = 0; v < 6; ++v) {
    char opt[256]; snprintf(opt, sizeof opt, "-cl-std=CL3.0 -cl-mad-enable -DT=%s -DACC=%s -DTX=%d -DTY=%d -DRM=%d -DRN=%d -DTM=%d -DTN=%d",
      V[v].t, V[v].acc, V[v].tx, V[v].ty, V[v].rm, V[v].rn, V[v].ty * V[v].rm, V[v].tx * V[v].rn);
    cl_program pr = clCreateProgramWithSource(c, 1, &SRC, NULL, &e);
    if (clBuildProgram(pr, 1, &d, opt, NULL, NULL)) { char log[8192]; clGetProgramBuildInfo(pr, d, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL); printf("build: %s\n", log); continue; }
    cl_kernel k = clCreateKernel(pr, "gemm_q8", &e);
    printf("%s A, %s acc, wg %dx%d, %dx%d per item (tile %dx%d):\n", V[v].t, V[v].acc, V[v].tx, V[v].ty, V[v].rm, V[v].rn, V[v].ty * V[v].rm, V[v].tx * V[v].rn);
    for (int s = 0; s < 4; ++s) {
      const int M = shapes[s][0], N = shapes[s][1], K = shapes[s][2]; const int half = !strcmp(V[v].t, "half");
      size_t na = (size_t)M * K; float *A = malloc(na * 4); uint16_t *Ah = malloc(na * 2); for (size_t i = 0; i < na; ++i) { A[i] = rnd(); Ah[i] = f2h(A[i]); }
      int8_t *W = malloc((size_t)N * K); uint16_t *S = malloc((size_t)N * K / 32 * 2); float *bias = calloc(N, 4);
      for (size_t i = 0; i < (size_t)N * K; ++i) W[i] = (int8_t)(rnd() * 250); for (size_t i = 0; i < (size_t)N * K / 32; ++i) S[i] = f2h(0.002f);
      cl_mem bA = clCreateBuffer(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, na * (half ? 2 : 4), half ? (void *)Ah : (void *)A, &e);
      cl_mem bW = clCreateBuffer(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)N * K, W, &e);
      cl_mem bS = clCreateBuffer(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)N * K / 32 * 2, S, &e);
      cl_mem bB = clCreateBuffer(c, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)N * 4, bias, &e);
      cl_mem bC = clCreateBuffer(c, CL_MEM_WRITE_ONLY, (size_t)M * N * 4, NULL, &e);
      clSetKernelArg(k, 0, sizeof bA, &bA); clSetKernelArg(k, 1, sizeof bW, &bW); clSetKernelArg(k, 2, sizeof bS, &bS); clSetKernelArg(k, 3, sizeof bB, &bB);
      clSetKernelArg(k, 4, sizeof bC, &bC); clSetKernelArg(k, 5, 4, &M); clSetKernelArg(k, 6, 4, &N); clSetKernelArg(k, 7, 4, &K);
      const int TM = V[v].ty * V[v].rm, TN = V[v].tx * V[v].rn;
      size_t lw[2] = { V[v].tx, V[v].ty }, gw[2] = { (size_t)((N + TN - 1) / TN) * V[v].tx, (size_t)((M + TM - 1) / TM) * V[v].ty };
      e = clEnqueueNDRangeKernel(q, k, 2, NULL, gw, lw, 0, NULL, NULL); clFinish(q);
      double t0 = now_ms(); const int R = 5; for (int r = 0; r < R; ++r) clEnqueueNDRangeKernel(q, k, 2, NULL, gw, lw, 0, NULL, NULL); clFinish(q); double ms = (now_ms() - t0) / R;
      // check 8 outputs vs CPU
      float *C = malloc((size_t)M * N * 4); clEnqueueReadBuffer(q, bC, CL_TRUE, 0, (size_t)M * N * 4, C, 0, NULL, NULL); double maxe = 0;
      for (int t = 0; t < 8; ++t) { int m = (t * 977) % M, n = (t * 1543) % N; double r = 0; for (int kk = 0; kk < K; ++kk) r += (double)A[(size_t)m * K + kk] * W[(size_t)n * K + kk] * 0.002f;
        double er = fabs(C[(size_t)m * N + n] - r) / (fabs(r) + 1e-3); if (er > maxe) maxe = er; }
      printf("  %-8s M %4d N %4d K %4d: %7.2f ms  %6.0f GFLOPS  (err %s: max rel %.1e)\n", names[s], M, N, K, ms, 2.0 * M * N * K / ms / 1e6, e ? "ENQUEUE FAIL" : "ok", maxe);
      clReleaseMemObject(bA); clReleaseMemObject(bW); clReleaseMemObject(bS); clReleaseMemObject(bB); clReleaseMemObject(bC); free(A); free(Ah); free(W); free(S); free(bias); free(C);
    }
  }
  return 0;
}
