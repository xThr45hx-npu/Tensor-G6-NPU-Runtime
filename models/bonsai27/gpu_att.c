// gpu_att.c: see gpu_att.h. OpenCL is dlopened (/vendor/lib64/libOpenCL.so -> PowerVR), so the binary has no link dependency.
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gpu_att.h"

#define CLF(X) X(clGetPlatformIDs) X(clGetDeviceIDs) X(clGetDeviceInfo) X(clCreateContext) X(clCreateCommandQueueWithProperties) \
  X(clCreateProgramWithSource) X(clBuildProgram) X(clGetProgramBuildInfo) X(clCreateKernel) X(clSetKernelArg) \
  X(clEnqueueNDRangeKernel) X(clFinish) X(clFlush) X(clCreateBuffer) X(clEnqueueWriteBuffer) X(clGetExtensionFunctionAddressForPlatform)
#define DECL(n) static __typeof__(n) *p_##n;
CLF(DECL)
static clImportMemoryARM_fn p_clImportMemoryARM;
static cl_context g_ctx; static cl_command_queue g_q; static cl_kernel g_kpre, g_kpost; static cl_mem g_hsb; static char g_name[256];
static int g_ahd, g_qh, g_kvh, g_gq;

static const char *SRC =
"#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
"__constant float F5[5] = { 1.0f, 0.9f, 0.8f, 0.7f, 0.6f };\n"
"static void fwht(__local float *x, int i) {                 /* unnormalized, the butterfly network of fwht256() */\n"
"  for (int len = 1; len < AHD; len <<= 1) {\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if ((i & len) == 0) { float a = x[i], b = x[i + len]; x[i] = a + b; x[i + len] = a - b; }\n"
"  }\n"
"  barrier(CLK_LOCAL_MEM_FENCE);\n"
"}\n"
"static float lsum(__local float *s, float v, int i) {\n"
"  s[i] = v; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int o = AHD / 2; o > 0; o >>= 1) { if (i < o) s[i] += s[i + o]; barrier(CLK_LOCAL_MEM_FENCE); }\n"
"  float r = s[0]; barrier(CLK_LOCAL_MEM_FENCE); return r;\n"
"}\n"
"static float lmax(__local float *s, float v, int i) {\n"
"  s[i] = v; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int o = AHD / 2; o > 0; o >>= 1) { if (i < o) s[i] = fmax(s[i], s[i + o]); barrier(CLK_LOCAL_MEM_FENCE); }\n"
"  float r = s[0]; barrier(CLK_LOCAL_MEM_FENCE); return r;\n"
"}\n"
"__kernel __attribute__((reqd_work_group_size(AHD, 1, 1)))\n"
"void att_pre(__global const float *Y, int ny, __global const float *qn, __global const float *kn, __global const float *hs,\n"
"             __global const float *rc, int nb, int T, __global float *Q, int t0, int t1, int srow0,\n"
"             __global uchar *kc0, __global uchar *kc1, __global uchar *kc2, __global uchar *kc3,\n"
"             __global uchar *vc0, __global uchar *vc1, __global uchar *vc2, __global uchar *vc3,\n"
"             __global float *ks0, __global float *ks1, __global float *ks2, __global float *ks3,\n"
"             __global float *vs0, __global float *vs1, __global float *vs2, __global float *vs3, float eps) {\n"
"  __local float x[AHD], s[AHD]; __local int cd[AHD];\n"
"  const int i = get_local_id(0), gid = get_group_id(0), R = T * GQ;\n"
"  int t, kind, H = 0, g = 0;                                  /* kind 0 = q head, 1 = k, 2 = v */\n"
"  if (gid < T * QH) { t = gid / QH; H = gid % QH; kind = 0; }\n"
"  else { const int k = gid - T * QH, r = k % (2 * KVH); t = t0 + k / (2 * KVH); g = r % KVH; kind = 1 + r / KVH; }\n"
"  if (kind == 0 && t >= nb) { Q[((H / GQ) * R + t * GQ + H % GQ) * AHD + i] = 0.0f; return; }   /* uniform per group */\n"
"  const int off = kind == 0 ? H * 2 * AHD : kind == 1 ? QH * 2 * AHD + g * AHD : QH * 2 * AHD + KVH * AHD + g * AHD;\n"
"  float v = Y[(size_t)t * ny + off + i];\n"
"  if (kind < 2) {                                             /* rmsnorm_w, then rope on the first NROT dims */\n"
"    const float ss = lsum(s, v * v, i), r = 1.0f / sqrt(ss / AHD + eps);\n"
"    v *= r * (kind == 0 ? qn[i] : kn[i]);\n"
"    x[i] = v; barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (i < NROT / 2) { const float cs = rc[(t * (NROT / 2) + i) * 2], sn = rc[(t * (NROT / 2) + i) * 2 + 1], a = x[i], b = x[i + NROT / 2];\n"
"      x[i] = a * cs - b * sn; x[i + NROT / 2] = a * sn + b * cs; }\n"
"  } else x[i] = v;\n"
"  barrier(CLK_LOCAL_MEM_FENCE);\n"
"  x[i] *= hs[i];\n"
"  fwht(x, i);\n"
"  v = x[i] * (1.0f / 16);\n"
"  if (kind == 0) { Q[((H / GQ) * R + t * GQ + H % GQ) * AHD + i] = v * (1.0f / 16); return; }\n"
"  const float amax = lmax(s, fabs(v), i); float best = INFINITY, bs = 0;   /* q4row: MSE-searched clip */\n"
"  for (int f = 0; f < 5 && amax > 0; ++f) {\n"
"    const float sc = amax * F5[f] / 7, inv = 1 / sc, c = fmin(fmax(rint(v * inv), -8.0f), 7.0f), d = c * sc - v;\n"
"    const float e = lsum(s, d * d, i);\n"
"    if (e < best) { best = e; bs = sc; }\n"
"  }\n"
"  const float inv = bs > 0 ? 1 / bs : 0;\n"
"  cd[i] = (int)fmin(fmax(rint(v * inv), -8.0f), 7.0f) + 8; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  const int row = srow0 + (t - t0);\n"
"  __global uchar *cb; __global float *sb;\n"
"  if (kind == 1) { cb = g == 0 ? kc0 : g == 1 ? kc1 : g == 2 ? kc2 : kc3; sb = g == 0 ? ks0 : g == 1 ? ks1 : g == 2 ? ks2 : ks3; }\n"
"  else           { cb = g == 0 ? vc0 : g == 1 ? vc1 : g == 2 ? vc2 : vc3; sb = g == 0 ? vs0 : g == 1 ? vs1 : g == 2 ? vs2 : vs3; }\n"
"  if ((i & 1) == 0) cb[(size_t)row * (AHD / 2) + i / 2] = (uchar)(cd[i] | cd[i + 1] << 4);\n"
"  if (i == 0) sb[row] = bs;\n"
"}\n"
"__kernel __attribute__((reqd_work_group_size(AHD, 1, 1)))\n"
"void att_post(__global const float *AO, __global const float *Y, int ny, __global const float *hs, int nb, int T,\n"
"              __global float *O, int no) {\n"
"  __local float x[AHD];\n"
"  const int i = get_local_id(0), gid = get_group_id(0), R = T * GQ, t = gid / QH, H = gid % QH, ts = t < nb ? t : nb - 1;\n"
"  x[i] = AO[((H / GQ) * R + (ts < T ? ts : T - 1) * GQ + H % GQ) * AHD + i];\n"
"  fwht(x, i);\n"
"  const float v = x[i] * (hs[i] / 16), gate = Y[(size_t)ts * ny + H * 2 * AHD + AHD + i];\n"
"  O[(size_t)t * no + H * AHD + i] = v / (1.0f + exp(-gate));\n"
"}\n";

const char *gatt_device(void) { return g_name; }

int gatt_init(const float *hs, int ahd, int nrot, int qh, int kvh, int gq) {
  if (g_ctx) return 0;
  void *L = dlopen("/vendor/lib64/libOpenCL.so", RTLD_NOW | RTLD_LOCAL); if (!L) L = dlopen("libOpenCL.so", RTLD_NOW | RTLD_LOCAL);
  if (!L) { fprintf(stderr, "[gpu_att] dlopen libOpenCL: %s\n", dlerror()); return -1; }
#define LOAD(n) if (!(p_##n = (__typeof__(n) *)dlsym(L, #n))) { fprintf(stderr, "[gpu_att] no %s\n", #n); return -1; }
  CLF(LOAD)
  cl_platform_id pl; cl_device_id dv; cl_int e;
  if (p_clGetPlatformIDs(1, &pl, NULL) || p_clGetDeviceIDs(pl, CL_DEVICE_TYPE_GPU, 1, &dv, NULL)) { fprintf(stderr, "[gpu_att] no GPU\n"); return -1; }
  p_clGetDeviceInfo(dv, CL_DEVICE_NAME, sizeof g_name - 1, g_name, NULL);
  p_clImportMemoryARM = (clImportMemoryARM_fn)p_clGetExtensionFunctionAddressForPlatform(pl, "clImportMemoryARM");
  if (!p_clImportMemoryARM) { fprintf(stderr, "[gpu_att] no clImportMemoryARM\n"); return -1; }
  g_ctx = p_clCreateContext(NULL, 1, &dv, NULL, NULL, &e); if (e) return -1;
  g_q = p_clCreateCommandQueueWithProperties(g_ctx, dv, NULL, &e); if (e) return -1;
  cl_program pr = p_clCreateProgramWithSource(g_ctx, 1, &SRC, NULL, &e); if (e) return -1;
  char opt[256]; snprintf(opt, sizeof opt, "-cl-std=CL3.0 -DAHD=%d -DNROT=%d -DQH=%d -DKVH=%d -DGQ=%d", ahd, nrot, qh, kvh, gq);
  if ((e = p_clBuildProgram(pr, 1, &dv, opt, NULL, NULL))) {
    static char log[16384]; p_clGetProgramBuildInfo(pr, dv, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
    fprintf(stderr, "[gpu_att] build %d:\n%s\n", e, log); return -1;
  }
  g_kpre = p_clCreateKernel(pr, "att_pre", &e); if (e) return -1;
  g_kpost = p_clCreateKernel(pr, "att_post", &e); if (e) return -1;
  g_ahd = ahd; g_qh = qh; g_kvh = kvh; g_gq = gq;
  g_hsb = gatt_buffer(hs, (size_t)ahd * 4); return g_hsb ? 0 : -1;
}

void *gatt_import(int fd, size_t n) {
  const cl_import_properties_arm pr[] = { CL_IMPORT_TYPE_ARM, CL_IMPORT_TYPE_DMA_BUF_ARM, 0 }; cl_int e;
  cl_mem m = p_clImportMemoryARM(g_ctx, CL_MEM_READ_WRITE, pr, &fd, n, &e);
  if (e) { fprintf(stderr, "[gpu_att] import fd %d (%zu B): %d\n", fd, n, e); return NULL; }
  return m;
}
void *gatt_buffer(const void *data, size_t n) {
  cl_int e; cl_mem m = p_clCreateBuffer(g_ctx, CL_MEM_READ_WRITE | (data ? CL_MEM_COPY_HOST_PTR : 0), n, (void *)data, &e);
  return e ? NULL : m;
}
void gatt_write(void *buf, const void *data, size_t n) { p_clEnqueueWriteBuffer(g_q, (cl_mem)buf, CL_TRUE, 0, n, data, 0, NULL, NULL); }

#define ARG(k, i, v) e |= p_clSetKernelArg(k, i, sizeof(v), &(v))
int gatt_pre(void *Y, int ny, void *qn, void *kn, void *rc, int nb, int T, void *Q, int t0, int t1, int srow0,
             void *const kc[], void *const vc[], void *const ks[], void *const vs[], float eps) {
  cl_int e = 0; int a = 0; cl_kernel k = g_kpre;
  ARG(k, a++, Y); ARG(k, a++, ny); ARG(k, a++, qn); ARG(k, a++, kn); ARG(k, a++, g_hsb); ARG(k, a++, rc); ARG(k, a++, nb); ARG(k, a++, T);
  ARG(k, a++, Q); ARG(k, a++, t0); ARG(k, a++, t1); ARG(k, a++, srow0);
  for (int g = 0; g < 4; ++g) ARG(k, a++, kc[g]);
  for (int g = 0; g < 4; ++g) ARG(k, a++, vc[g]);
  for (int g = 0; g < 4; ++g) ARG(k, a++, ks[g]);
  for (int g = 0; g < 4; ++g) ARG(k, a++, vs[g]);
  ARG(k, a++, eps);
  if (e) { fprintf(stderr, "[gpu_att] pre args %d\n", e); return -1; }
  const size_t lw = g_ahd, gw = (size_t)g_ahd * (T * g_qh + (t1 - t0) * 2 * g_kvh);
  return p_clEnqueueNDRangeKernel(g_q, k, 1, NULL, &gw, &lw, 0, NULL, NULL);
}
int gatt_post(void *AO, void *Y, int ny, int nb, int T, void *O, int no, int orows) {
  cl_int e = 0; int a = 0; cl_kernel k = g_kpost;
  ARG(k, a++, AO); ARG(k, a++, Y); ARG(k, a++, ny); ARG(k, a++, g_hsb); ARG(k, a++, nb); ARG(k, a++, T); ARG(k, a++, O); ARG(k, a++, no);
  if (e) { fprintf(stderr, "[gpu_att] post args %d\n", e); return -1; }
  const size_t lw = g_ahd, gw = (size_t)g_ahd * orows * g_qh;
  return p_clEnqueueNDRangeKernel(g_q, k, 1, NULL, &gw, &lw, 0, NULL, NULL);
}
int gatt_finish(void) { return p_clFinish(g_q); }
