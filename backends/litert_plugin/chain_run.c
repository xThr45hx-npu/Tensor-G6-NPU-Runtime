// chain_run.c — zero-copy chaining of two LiteRT compiled models on the Tensor G6 NPU (LiteRT C API).
// model1's output tensor buffer IS model2's input buffer (no host copy). Reference = host-copy pipeline.
// Modes compared in one process, same input:
//   copy   : m1 -> managed out ; lock+memcpy -> managed m2 input ; m2      (reference)
//   shared : m1 -> buffer X    ; m2 reads X directly                         (managed buffer from m1's out reqs)
//   dmabuf : m1 -> D ; m2 reads D, D = our /dev/dma_heap/system buffer wrapped via
//            LiteRtCreateTensorBufferFromDmaBufBuffer                         (CR_DMABUF=1)
// Env: CR_PLUGIN_DIR (compiler plugin dir -> JIT), CR_CACHE_DIR (kLiteRtEnvOptionTagCompilerCacheDir).
// Build: clang -O2 -std=c11 chain_run.c -o chain_run -L$HUB -lLiteRt -Wl,--allow-shlib-undefined -ldl -lm
// Run as root: LD_PRELOAD=libwaitfix.so LD_LIBRARY_PATH=$HUB:/system/lib64:/vendor/lib64
//   chain_run <dispatch_dir> <model1.tflite> <model2.tflite> <in1.bin> <outdir> [iters] [m1_gold_out.bin]
#define _GNU_SOURCE
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <linux/dma-heap.h>

typedef struct LiteRtEnvironmentT* LiteRtEnvironment;
typedef struct LiteRtModelT* LiteRtModel;
typedef struct LiteRtCompiledModelT* LiteRtCompiledModel;
typedef struct LiteRtOptionsT* LiteRtOptions;
typedef struct LiteRtTensorBufferT* LiteRtTensorBuffer;
typedef struct LiteRtTensorBufferRequirementsT* LiteRtTensorBufferRequirements;
typedef struct LiteRtTensorT* LiteRtTensor;
typedef struct LiteRtSignatureT* LiteRtSignature;
typedef int LiteRtStatus;
typedef size_t LiteRtParamIndex;
typedef int LiteRtTensorBufferType;
#define kLiteRtHwAcceleratorNpu (1 << 2)
typedef enum { kLiteRtAnyTypeString = 8 } LiteRtAnyType;
typedef struct { int type; union { bool b; int64_t i; double r; const char* s; const void* p; }; } LiteRtAny;
enum { kTagCompilerPluginLibraryDir = 0, kTagDispatchLibraryDir = 1, kTagCompilerCacheDir = 18 };
typedef struct { int tag; LiteRtAny value; } LiteRtEnvOption;
enum { kLockRead = 0, kLockWrite = 1 };
typedef struct { unsigned int rank : 7; bool has_strides : 1; int32_t dims[8]; uint32_t strides[8]; } LiteRtLayout;
typedef struct { int32_t element_type; LiteRtLayout layout; } LiteRtRankedTensorType;
typedef void (*LiteRtDmaBufDeallocator)(void*);

LiteRtStatus LiteRtCreateEnvironment(int, const LiteRtEnvOption*, LiteRtEnvironment*);
void LiteRtDestroyEnvironment(LiteRtEnvironment);
LiteRtStatus LiteRtCreateModelFromFile(LiteRtEnvironment, const char*, LiteRtModel*);
void LiteRtDestroyModel(LiteRtModel);
LiteRtStatus LiteRtCreateOptions(LiteRtOptions*);
void LiteRtDestroyOptions(LiteRtOptions);
LiteRtStatus LiteRtSetOptionsHardwareAccelerators(LiteRtOptions, int);
LiteRtStatus LiteRtCreateCompiledModel(LiteRtEnvironment, LiteRtModel, LiteRtOptions, LiteRtCompiledModel*);
void LiteRtDestroyCompiledModel(LiteRtCompiledModel);
LiteRtStatus LiteRtCompiledModelIsFullyAccelerated(LiteRtCompiledModel, bool*);
LiteRtStatus LiteRtGetModelSignature(LiteRtModel, LiteRtParamIndex, LiteRtSignature*);
LiteRtStatus LiteRtGetNumSignatureInputs(LiteRtSignature, LiteRtParamIndex*);
LiteRtStatus LiteRtGetNumSignatureOutputs(LiteRtSignature, LiteRtParamIndex*);
LiteRtStatus LiteRtGetSignatureInputTensorByIndex(LiteRtSignature, LiteRtParamIndex, LiteRtTensor*);
LiteRtStatus LiteRtGetSignatureOutputTensorByIndex(LiteRtSignature, LiteRtParamIndex, LiteRtTensor*);
LiteRtStatus LiteRtGetSignatureOutputName(LiteRtSignature, LiteRtParamIndex, const char**);
LiteRtStatus LiteRtGetRankedTensorType(LiteRtTensor, LiteRtRankedTensorType*);
LiteRtStatus LiteRtGetCompiledModelInputBufferRequirements(LiteRtCompiledModel, LiteRtParamIndex, LiteRtParamIndex, LiteRtTensorBufferRequirements*);
LiteRtStatus LiteRtGetCompiledModelOutputBufferRequirements(LiteRtCompiledModel, LiteRtParamIndex, LiteRtParamIndex, LiteRtTensorBufferRequirements*);
LiteRtStatus LiteRtGetNumTensorBufferRequirementsSupportedBufferTypes(LiteRtTensorBufferRequirements, int*);
LiteRtStatus LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(LiteRtTensorBufferRequirements, int, LiteRtTensorBufferType*);
LiteRtStatus LiteRtGetTensorBufferRequirementsBufferSize(LiteRtTensorBufferRequirements, size_t*);
LiteRtStatus LiteRtCreateManagedTensorBufferFromRequirements(LiteRtEnvironment, const LiteRtRankedTensorType*, LiteRtTensorBufferRequirements, LiteRtTensorBuffer*);
LiteRtStatus LiteRtCreateTensorBufferFromDmaBufBuffer(const LiteRtRankedTensorType*, void*, int, size_t, size_t, LiteRtDmaBufDeallocator, LiteRtTensorBuffer*);
LiteRtStatus LiteRtGetTensorBufferType(LiteRtTensorBuffer, LiteRtTensorBufferType*);
LiteRtStatus LiteRtGetTensorBufferPackedSize(LiteRtTensorBuffer, size_t*);
LiteRtStatus LiteRtLockTensorBuffer(LiteRtTensorBuffer, void**, int);
LiteRtStatus LiteRtUnlockTensorBuffer(LiteRtTensorBuffer);
void LiteRtDestroyTensorBuffer(LiteRtTensorBuffer);
LiteRtStatus LiteRtRunCompiledModel(LiteRtCompiledModel, LiteRtParamIndex, size_t, LiteRtTensorBuffer*, size_t, LiteRtTensorBuffer*);

#define CK(call) do { LiteRtStatus _s = (call); if (_s) { fprintf(stderr, "[FAIL] %s -> status %d (line %d)\n", #call, _s, __LINE__); return 2; } } while (0)
#define MAXO 32
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static const char* btype(int t) {
  switch (t) { case 1: return "HostMemory"; case 2: return "Ahwb"; case 3: return "Ion"; case 4: return "DmaBuf";
               case 5: return "FastRpc"; default: return "other"; }
}
static void show_reqs(const char* tag, LiteRtTensorBufferRequirements r) {
  int n = 0; size_t sz = 0; LiteRtGetNumTensorBufferRequirementsSupportedBufferTypes(r, &n);
  LiteRtGetTensorBufferRequirementsBufferSize(r, &sz);
  fprintf(stderr, "  %-10s size=%zu supported:", tag, sz);
  for (int i = 0; i < n; ++i) { LiteRtTensorBufferType t = 0; LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(r, i, &t); fprintf(stderr, " %s(%d)", btype(t), t); }
  fprintf(stderr, "\n");
}
static int same_type(const LiteRtRankedTensorType* a, const LiteRtRankedTensorType* b) {
  if (a->element_type != b->element_type || a->layout.rank != b->layout.rank) return 0;
  for (unsigned i = 0; i < a->layout.rank; ++i) if (a->layout.dims[i] != b->layout.dims[i]) return 0;
  return 1;
}
static int heap_alloc(size_t len, int* fd, void** addr) {
  int h = open("/dev/dma_heap/system", O_RDWR | O_CLOEXEC); if (h < 0) { perror("dma_heap"); return -1; }
  struct dma_heap_allocation_data a = { .len = (len + 4095) & ~(size_t)4095, .fd_flags = O_RDWR | O_CLOEXEC };
  int r = ioctl(h, DMA_HEAP_IOCTL_ALLOC, &a); close(h); if (r < 0) { perror("DMA_HEAP_IOCTL_ALLOC"); return -1; }
  *fd = a.fd; *addr = mmap(NULL, a.len, PROT_READ | PROT_WRITE, MAP_SHARED, a.fd, 0);
  return *addr == MAP_FAILED ? -1 : 0;
}
static int snap(LiteRtTensorBuffer b, uint8_t** dst, size_t* n) {        // copy a buffer's bytes out (for compare)
  CK(LiteRtGetTensorBufferPackedSize(b, n)); void* h = NULL; CK(LiteRtLockTensorBuffer(b, &h, kLockRead));
  *dst = malloc(*n); memcpy(*dst, h, *n); CK(LiteRtUnlockTensorBuffer(b)); return 0;
}
static int scribble(LiteRtTensorBuffer b) {                               // make sure outputs are really rewritten
  size_t n = 0; CK(LiteRtGetTensorBufferPackedSize(b, &n)); void* h = NULL; CK(LiteRtLockTensorBuffer(b, &h, kLockWrite));
  memset(h, 0xA5, n); CK(LiteRtUnlockTensorBuffer(b)); return 0;
}

int main(int argc, char** argv) {
  if (argc < 6) { fprintf(stderr, "usage: %s <dispatch_dir> <m1> <m2> <in1.bin> <outdir> [iters] [m1_gold.bin]\n", argv[0]); return 1; }
  const char *disp = argv[1], *p1 = argv[2], *p2 = argv[3], *inf = argv[4], *outd = argv[5], *gold = argc > 7 ? argv[7] : NULL;
  int iters = argc > 6 ? atoi(argv[6]) : 50;
  dup2(2, 1);
  LiteRtEnvOption eo[3]; int ne = 0;
  eo[ne].tag = kTagDispatchLibraryDir; eo[ne].value.type = kLiteRtAnyTypeString; eo[ne++].value.s = disp;
  const char *pd = getenv("CR_PLUGIN_DIR"), *cd = getenv("CR_CACHE_DIR");
  if (pd && *pd) { eo[ne].tag = kTagCompilerPluginLibraryDir; eo[ne].value.type = kLiteRtAnyTypeString; eo[ne++].value.s = pd; }
  if (cd && *cd) { eo[ne].tag = kTagCompilerCacheDir; eo[ne].value.type = kLiteRtAnyTypeString; eo[ne++].value.s = cd; }
  LiteRtEnvironment env = NULL; CK(LiteRtCreateEnvironment(ne, eo, &env));
  LiteRtModel m[2] = {0}; LiteRtCompiledModel cm[2] = {0}; LiteRtSignature sg[2] = {0}; LiteRtOptions op = NULL;
  CK(LiteRtCreateOptions(&op)); CK(LiteRtSetOptionsHardwareAccelerators(op, kLiteRtHwAcceleratorNpu));
  const char* paths[2] = { p1, p2 };
  for (int k = 0; k < 2; ++k) {
    double a = now_ms();
    CK(LiteRtCreateModelFromFile(env, paths[k], &m[k])); CK(LiteRtCreateCompiledModel(env, m[k], op, &cm[k]));
    bool f = false; CK(LiteRtCompiledModelIsFullyAccelerated(cm[k], &f)); CK(LiteRtGetModelSignature(m[k], 0, &sg[k]));
    fprintf(stderr, "[load] m%d %s fully_accel=%d %.1f ms\n", k + 1, paths[k], f, now_ms() - a);
  }
  LiteRtParamIndex i1, o1, i2, o2;
  CK(LiteRtGetNumSignatureInputs(sg[0], &i1)); CK(LiteRtGetNumSignatureOutputs(sg[0], &o1));
  CK(LiteRtGetNumSignatureInputs(sg[1], &i2)); CK(LiteRtGetNumSignatureOutputs(sg[1], &o2));
  if (i1 != 1 || o1 != 1 || i2 != 1 || o2 > MAXO) { fprintf(stderr, "[FAIL] need 1-in/1-out -> 1-in chain (got %zu/%zu -> %zu/%zu)\n", i1, o1, i2, o2); return 3; }
  LiteRtTensor t; LiteRtRankedTensorType ty_in1, ty_mid1, ty_mid2, ty_out[MAXO];
  memset(&ty_in1, 0, sizeof ty_in1); memset(&ty_mid1, 0, sizeof ty_mid1); memset(&ty_mid2, 0, sizeof ty_mid2); memset(ty_out, 0, sizeof ty_out);
  CK(LiteRtGetSignatureInputTensorByIndex(sg[0], 0, &t)); CK(LiteRtGetRankedTensorType(t, &ty_in1));
  CK(LiteRtGetSignatureOutputTensorByIndex(sg[0], 0, &t)); CK(LiteRtGetRankedTensorType(t, &ty_mid1));
  CK(LiteRtGetSignatureInputTensorByIndex(sg[1], 0, &t)); CK(LiteRtGetRankedTensorType(t, &ty_mid2));
  if (!same_type(&ty_mid1, &ty_mid2)) { fprintf(stderr, "[FAIL] m1 output type != m2 input type\n"); return 3; }
  fprintf(stderr, "[types] m1.out == m2.in (elem %d, rank %u)\n", ty_mid1.element_type, ty_mid1.layout.rank);

  LiteRtTensorBufferRequirements r_in1, r_mid1, r_mid2, r_out[MAXO];
  CK(LiteRtGetCompiledModelInputBufferRequirements(cm[0], 0, 0, &r_in1));
  CK(LiteRtGetCompiledModelOutputBufferRequirements(cm[0], 0, 0, &r_mid1));
  CK(LiteRtGetCompiledModelInputBufferRequirements(cm[1], 0, 0, &r_mid2));
  show_reqs("m1.in", r_in1); show_reqs("m1.out", r_mid1); show_reqs("m2.in", r_mid2);
  LiteRtTensorBuffer in1, mid_out, mid_in, outs[MAXO];
  CK(LiteRtCreateManagedTensorBufferFromRequirements(env, &ty_in1, r_in1, &in1));
  CK(LiteRtCreateManagedTensorBufferFromRequirements(env, &ty_mid1, r_mid1, &mid_out));
  CK(LiteRtCreateManagedTensorBufferFromRequirements(env, &ty_mid2, r_mid2, &mid_in));
  for (size_t o = 0; o < o2; ++o) {
    CK(LiteRtGetSignatureOutputTensorByIndex(sg[1], o, &t)); CK(LiteRtGetRankedTensorType(t, &ty_out[o]));
    CK(LiteRtGetCompiledModelOutputBufferRequirements(cm[1], 0, o, &r_out[o]));
    if (o == 0) show_reqs("m2.out0", r_out[0]);
    CK(LiteRtCreateManagedTensorBufferFromRequirements(env, &ty_out[o], r_out[o], &outs[o]));
  }
  LiteRtTensorBufferType bt = 0; LiteRtGetTensorBufferType(mid_out, &bt);
  fprintf(stderr, "[buffers] managed intermediate type = %s(%d)\n", btype(bt), bt);
  { size_t sz = 0; CK(LiteRtGetTensorBufferPackedSize(in1, &sz)); FILE* f = fopen(inf, "rb"); void* h = NULL;
    CK(LiteRtLockTensorBuffer(in1, &h, kLockWrite)); size_t got = f ? fread(h, 1, sz, f) : 0; CK(LiteRtUnlockTensorBuffer(in1));
    if (f) fclose(f); if (got != sz) { fprintf(stderr, "[FAIL] %s: %zu of %zu B\n", inf, got, sz); return 3; } }

  // --- copy (reference) ---
  for (size_t o = 0; o < o2; ++o) if (scribble(outs[o])) return 2;
  CK(LiteRtRunCompiledModel(cm[0], 0, 1, &in1, 1, &mid_out));
  { void *s = NULL, *d = NULL; size_t n = 0; CK(LiteRtGetTensorBufferPackedSize(mid_out, &n));
    CK(LiteRtLockTensorBuffer(mid_out, &s, kLockRead)); CK(LiteRtLockTensorBuffer(mid_in, &d, kLockWrite));
    memcpy(d, s, n); CK(LiteRtUnlockTensorBuffer(mid_in)); CK(LiteRtUnlockTensorBuffer(mid_out)); }
  CK(LiteRtRunCompiledModel(cm[1], 0, 1, &mid_in, o2, outs));
  uint8_t *ref[MAXO], *mid_ref; size_t refn[MAXO], midn;
  if (snap(mid_out, &mid_ref, &midn)) return 2;
  for (size_t o = 0; o < o2; ++o) if (snap(outs[o], &ref[o], &refn[o])) return 2;
  if (gold) { FILE* f = fopen(gold, "rb"); uint8_t* g = malloc(midn); size_t got = f ? fread(g, 1, midn, f) : 0; if (f) fclose(f);
    fprintf(stderr, "[gold] m1 output vs %s: %s\n", gold, got == midn && !memcmp(g, mid_ref, midn) ? "BIT-IDENTICAL" : "differs"); free(g); }

  // --- shared managed buffer: m1 writes mid_out, m2 reads mid_out ---
  int shared_ok = 1;
  for (size_t o = 0; o < o2; ++o) if (scribble(outs[o])) return 2;
  CK(LiteRtRunCompiledModel(cm[0], 0, 1, &in1, 1, &mid_out));
  LiteRtStatus s2 = LiteRtRunCompiledModel(cm[1], 0, 1, &mid_out, o2, outs);
  if (s2) { fprintf(stderr, "[shared] m2 refused m1's output buffer: status %d\n", s2); shared_ok = 0; }
  else for (size_t o = 0; o < o2; ++o) { uint8_t* x; size_t n; if (snap(outs[o], &x, &n)) return 2;
    if (n != refn[o] || memcmp(x, ref[o], n)) { fprintf(stderr, "[shared] output %zu DIFFERS from copy reference\n", o); shared_ok = 0; } free(x); }
  if (shared_ok) fprintf(stderr, "[shared] all %zu outputs BIT-IDENTICAL to the copy pipeline\n", o2);

  // --- our dma-buf as the intermediate ---
  int dma_ok = -1; LiteRtTensorBuffer dmab = NULL; int dfd = -1; void* daddr = NULL; size_t dsz = 0;
  if (getenv("CR_DMABUF")) {
    dma_ok = 1; CK(LiteRtGetTensorBufferRequirementsBufferSize(r_mid1, &dsz));
    if (heap_alloc(dsz, &dfd, &daddr)) return 4;
    LiteRtStatus s = LiteRtCreateTensorBufferFromDmaBufBuffer(&ty_mid1, daddr, dfd, dsz, 0, NULL, &dmab);
    if (s) { fprintf(stderr, "[dmabuf] wrap failed: status %d\n", s); dma_ok = 0; }
    else {
      for (size_t o = 0; o < o2; ++o) if (scribble(outs[o])) return 2;
      memset(daddr, 0xA5, dsz);
      LiteRtStatus a = LiteRtRunCompiledModel(cm[0], 0, 1, &in1, 1, &dmab), b = a ? a : LiteRtRunCompiledModel(cm[1], 0, 1, &dmab, o2, outs);
      if (a || b) { fprintf(stderr, "[dmabuf] run failed: m1 %d m2 %d\n", a, b); dma_ok = 0; }
      else {
        if (memcmp(daddr, mid_ref, midn)) { fprintf(stderr, "[dmabuf] intermediate (read via OUR mmap) differs\n"); dma_ok = 0; }
        for (size_t o = 0; o < o2; ++o) { uint8_t* x; size_t n; if (snap(outs[o], &x, &n)) return 2;
          if (n != refn[o] || memcmp(x, ref[o], n)) { fprintf(stderr, "[dmabuf] output %zu DIFFERS\n", o); dma_ok = 0; } free(x); }
        if (dma_ok) fprintf(stderr, "[dmabuf] our heap fd %d shared m1->m2: intermediate + all %zu outputs BIT-IDENTICAL\n", dfd, o2);
      }
    }
  }

  // --- timing ---
  double tc = 0, ts = 0, td = 0, bc = 1e30, bs = 1e30, bd = 1e30;
  for (int k = 0; k < iters; ++k) {
    double a = now_ms();
    CK(LiteRtRunCompiledModel(cm[0], 0, 1, &in1, 1, &mid_out));
    { void *s = NULL, *d = NULL; CK(LiteRtLockTensorBuffer(mid_out, &s, kLockRead)); CK(LiteRtLockTensorBuffer(mid_in, &d, kLockWrite));
      memcpy(d, s, midn); CK(LiteRtUnlockTensorBuffer(mid_in)); CK(LiteRtUnlockTensorBuffer(mid_out)); }
    CK(LiteRtRunCompiledModel(cm[1], 0, 1, &mid_in, o2, outs));
    double d1 = now_ms() - a; tc += d1; if (d1 < bc) bc = d1;
    if (shared_ok) { a = now_ms(); CK(LiteRtRunCompiledModel(cm[0], 0, 1, &in1, 1, &mid_out)); CK(LiteRtRunCompiledModel(cm[1], 0, 1, &mid_out, o2, outs));
      d1 = now_ms() - a; ts += d1; if (d1 < bs) bs = d1; }
    if (dma_ok == 1) { a = now_ms(); CK(LiteRtRunCompiledModel(cm[0], 0, 1, &in1, 1, &dmab)); CK(LiteRtRunCompiledModel(cm[1], 0, 1, &dmab, o2, outs));
      d1 = now_ms() - a; td += d1; if (d1 < bd) bd = d1; }
  }
  fprintf(stderr, "RESULT iters=%d copy avg %.3f best %.3f ms", iters, tc / iters, bc);
  if (shared_ok) fprintf(stderr, " | shared avg %.3f best %.3f ms", ts / iters, bs);
  if (dma_ok == 1) fprintf(stderr, " | dmabuf avg %.3f best %.3f ms", td / iters, bd);
  fprintf(stderr, "\n");
  char path[4096];
  for (size_t o = 0; o < o2; ++o) { const char* on = NULL; LiteRtGetSignatureOutputName(sg[1], o, &on);
    snprintf(path, sizeof path, "%s/%s.bin", outd, on ? on : "out"); FILE* f = fopen(path, "wb"); if (f) { fwrite(ref[o], 1, refn[o], f); fclose(f); } }
  return shared_ok ? 0 : 5;
}
