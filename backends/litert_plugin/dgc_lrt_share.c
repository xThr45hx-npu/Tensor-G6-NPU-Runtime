// dgc_lrt_share.c — one dma-buf shared between a DGC0-direct program (libnpu_g6 / DarwinnApi2) and a LiteRT
// compiled model (dispatch / SouthBound) in ONE process. model1 runs via g6_submit into a g6_alloc buffer; that
// buffer's fd is wrapped with LiteRtCreateTensorBufferFromDmaBufBuffer and fed to model2 on the NPU through LiteRT.
// Build: clang -O2 -std=c11 -I$RT/core/include dgc_lrt_share.c $RT/core/src/npu_g6.c -o dgc_lrt_share \
//          -L$HUB -lLiteRt -Wl,--allow-shlib-undefined -ldl -lm
// Run as root: G6_MPS=6 G6_WL_TPU=6 G6_WL_MEM=6 LD_PRELOAD=libwaitfix.so LD_LIBRARY_PATH=$HUB:/system/lib64:/vendor/lib64
//   dgc_lrt_share <m1_dgc_dir> <in1.bin> <dispatch_dir> <m2_compiled.tflite> <ref_dir> [m1_gold.bin]
#define _GNU_SOURCE
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "npu_g6.h"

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
typedef struct { int type; union { bool b; int64_t i; double r; const char* s; const void* p; }; } LiteRtAny;
typedef struct { int tag; LiteRtAny value; } LiteRtEnvOption;
typedef struct { unsigned int rank : 7; bool has_strides : 1; int32_t dims[8]; uint32_t strides[8]; } LiteRtLayout;
typedef struct { int32_t element_type; LiteRtLayout layout; } LiteRtRankedTensorType;
LiteRtStatus LiteRtCreateEnvironment(int, const LiteRtEnvOption*, LiteRtEnvironment*);
LiteRtStatus LiteRtCreateModelFromFile(LiteRtEnvironment, const char*, LiteRtModel*);
LiteRtStatus LiteRtCreateOptions(LiteRtOptions*);
LiteRtStatus LiteRtSetOptionsHardwareAccelerators(LiteRtOptions, int);
LiteRtStatus LiteRtCreateCompiledModel(LiteRtEnvironment, LiteRtModel, LiteRtOptions, LiteRtCompiledModel*);
LiteRtStatus LiteRtGetModelSignature(LiteRtModel, LiteRtParamIndex, LiteRtSignature*);
LiteRtStatus LiteRtGetNumSignatureOutputs(LiteRtSignature, LiteRtParamIndex*);
LiteRtStatus LiteRtGetSignatureInputTensorByIndex(LiteRtSignature, LiteRtParamIndex, LiteRtTensor*);
LiteRtStatus LiteRtGetSignatureOutputTensorByIndex(LiteRtSignature, LiteRtParamIndex, LiteRtTensor*);
LiteRtStatus LiteRtGetSignatureOutputName(LiteRtSignature, LiteRtParamIndex, const char**);
LiteRtStatus LiteRtGetRankedTensorType(LiteRtTensor, LiteRtRankedTensorType*);
LiteRtStatus LiteRtGetCompiledModelInputBufferRequirements(LiteRtCompiledModel, LiteRtParamIndex, LiteRtParamIndex, LiteRtTensorBufferRequirements*);
LiteRtStatus LiteRtGetCompiledModelOutputBufferRequirements(LiteRtCompiledModel, LiteRtParamIndex, LiteRtParamIndex, LiteRtTensorBufferRequirements*);
LiteRtStatus LiteRtGetTensorBufferRequirementsBufferSize(LiteRtTensorBufferRequirements, size_t*);
LiteRtStatus LiteRtCreateManagedTensorBufferFromRequirements(LiteRtEnvironment, const LiteRtRankedTensorType*, LiteRtTensorBufferRequirements, LiteRtTensorBuffer*);
LiteRtStatus LiteRtCreateTensorBufferFromDmaBufBuffer(const LiteRtRankedTensorType*, void*, int, size_t, size_t, void (*)(void*), LiteRtTensorBuffer*);
LiteRtStatus LiteRtGetTensorBufferPackedSize(LiteRtTensorBuffer, size_t*);
LiteRtStatus LiteRtLockTensorBuffer(LiteRtTensorBuffer, void**, int);
LiteRtStatus LiteRtUnlockTensorBuffer(LiteRtTensorBuffer);
LiteRtStatus LiteRtRunCompiledModel(LiteRtCompiledModel, LiteRtParamIndex, size_t, LiteRtTensorBuffer*, size_t, LiteRtTensorBuffer*);
#define CK(c) do { LiteRtStatus _s = (c); if (_s) { fprintf(stderr, "[FAIL] %s -> %d (line %d)\n", #c, _s, __LINE__); return 2; } } while (0)
#define PAD64(n) (((n) + 63) & ~(size_t)63)

int main(int argc, char** argv) {
  if (argc < 6) { fprintf(stderr, "usage: %s <m1_dgc_dir> <in1.bin> <dispatch_dir> <m2.tflite> <ref_dir> [m1_gold.bin]\n", argv[0]); return 1; }
  // --- model2 through LiteRT first: learn the input requirement size ---
  LiteRtEnvOption eo = { 1, { .type = 8, .s = argv[3] } };   // kLiteRtEnvOptionTagDispatchLibraryDir
  LiteRtEnvironment env; CK(LiteRtCreateEnvironment(1, &eo, &env));
  LiteRtModel m; CK(LiteRtCreateModelFromFile(env, argv[4], &m));
  LiteRtOptions op; CK(LiteRtCreateOptions(&op)); CK(LiteRtSetOptionsHardwareAccelerators(op, 1 << 2));
  LiteRtCompiledModel cm; CK(LiteRtCreateCompiledModel(env, m, op, &cm));
  LiteRtSignature sg; CK(LiteRtGetModelSignature(m, 0, &sg));
  LiteRtTensor t; LiteRtRankedTensorType tin; memset(&tin, 0, sizeof tin);
  CK(LiteRtGetSignatureInputTensorByIndex(sg, 0, &t)); CK(LiteRtGetRankedTensorType(t, &tin));
  LiteRtTensorBufferRequirements rin; CK(LiteRtGetCompiledModelInputBufferRequirements(cm, 0, 0, &rin));
  size_t req = 0; CK(LiteRtGetTensorBufferRequirementsBufferSize(rin, &req));
  LiteRtParamIndex no; CK(LiteRtGetNumSignatureOutputs(sg, &no));
  LiteRtTensorBuffer outs[32];
  for (size_t o = 0; o < no; ++o) {
    LiteRtRankedTensorType ty; memset(&ty, 0, sizeof ty); CK(LiteRtGetSignatureOutputTensorByIndex(sg, o, &t)); CK(LiteRtGetRankedTensorType(t, &ty));
    LiteRtTensorBufferRequirements r; CK(LiteRtGetCompiledModelOutputBufferRequirements(cm, 0, o, &r));
    CK(LiteRtCreateManagedTensorBufferFromRequirements(env, &ty, r, &outs[o]));
  }
  // --- model1 DGC0 direct via libnpu_g6, writing into a g6_alloc dma-buf ---
  g6_dev* d = g6_open(6); if (!d) return 3;
  g6_prog* p = g6_load(d, argv[1]); if (!p) return 3;
  void* g = g6_bind(d, p, NULL); if (!g) return 3;
  size_t isz = g6_in_size(g, 0), osz = g6_out_size(g, 0), shsz = PAD64(osz) > req ? PAD64(osz) : req;
  g6_buf* bi = g6_alloc(d, PAD64(isz)); g6_buf* sh = g6_alloc(d, shsz); if (!bi || !sh) return 3;
  FILE* f = fopen(argv[2], "rb"); if (!f || fread(bi->host, 1, isz, f) != isz) { fprintf(stderr, "[FAIL] read %s\n", argv[2]); return 3; } fclose(f);
  g6_flush(bi); memset(sh->host, 0xA5, shsz); g6_flush(sh);
  double a = g6_now_ms(); void* rq = g6_submit(d, g, &bi, 1, &sh, 1); if (!rq || g6_wait(rq)) return 4;
  g6_invalidate(sh); fprintf(stderr, "[dgc0] m1 ran in %.3f ms into g6_alloc fd %d (%zu B, LiteRT req %zu B)\n", g6_now_ms() - a, sh->fd, osz, req);
  if (argc > 6) { uint8_t* gb = malloc(osz); FILE* gf = fopen(argv[6], "rb"); size_t got = gf ? fread(gb, 1, osz, gf) : 0; if (gf) fclose(gf);
    fprintf(stderr, "[dgc0] m1 output vs gold: %s\n", got == osz && !memcmp(gb, sh->host, osz) ? "BIT-IDENTICAL" : "differs"); }
  // --- the SAME dma-buf as model2's LiteRT input ---
  LiteRtTensorBuffer tb; LiteRtStatus s = LiteRtCreateTensorBufferFromDmaBufBuffer(&tin, sh->host, sh->fd, shsz, 0, NULL, &tb);
  if (s) { fprintf(stderr, "[share] wrap g6 fd failed: %d\n", s); return 5; }
  s = LiteRtRunCompiledModel(cm, 0, 1, &tb, no, outs);
  if (s) { fprintf(stderr, "[share] LiteRT run on the g6 buffer failed: %d\n", s); return 5; }
  int ok = 1; char path[4096];
  for (size_t o = 0; o < no; ++o) {
    const char* on; LiteRtGetSignatureOutputName(sg, o, &on); snprintf(path, sizeof path, "%s/%s.bin", argv[5], on);
    size_t n; CK(LiteRtGetTensorBufferPackedSize(outs[o], &n)); void* h; CK(LiteRtLockTensorBuffer(outs[o], &h, 0));
    uint8_t* r = malloc(n); FILE* rf = fopen(path, "rb"); size_t got = rf ? fread(r, 1, n, rf) : 0; if (rf) fclose(rf);
    if (got != n || memcmp(r, h, n)) { fprintf(stderr, "[share] output %s differs from reference\n", on); ok = 0; }
    CK(LiteRtUnlockTensorBuffer(outs[o])); free(r);
  }
  fprintf(stderr, ok ? "[share] DGC0-direct m1 -> shared g6 dma-buf -> LiteRT m2: all %zu outputs BIT-IDENTICAL to the LiteRT copy pipeline\n"
                     : "[share] %zu outputs checked, mismatch above\n", no);
  return ok ? 0 : 6;
}
