// motion_run.c — run one AOT-compiled (DISPATCH_OP) tflite on the Tensor G6 NPU via the LiteRT C API,
// inputs as name=raw_file (matched to signature input names), ALL outputs dumped to <outprefix>.<name>.bin.
// Derived from santafe/npu_run2.c. Build:
//   clang -O2 -std=c11 motion_run.c -o motion_run -L$HUB -lLiteRt -Wl,--allow-shlib-undefined -ldl -lm
// Run as root, LD_PRELOAD=libwaitfix.so, LD_LIBRARY_PATH=$HUB:/vendor/lib64 (HUB=~/agents/G6_NPU_Models).

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>

// ───────────────────── LiteRT C API (inline; verified, gallery-matched) ─────────────────────
typedef struct LiteRtEnvironmentT*              LiteRtEnvironment;
typedef struct LiteRtModelT*                    LiteRtModel;
typedef struct LiteRtCompiledModelT*            LiteRtCompiledModel;
typedef struct LiteRtOptionsT*                  LiteRtOptions;
typedef struct LiteRtTensorBufferT*             LiteRtTensorBuffer;
typedef struct LiteRtTensorBufferRequirementsT* LiteRtTensorBufferRequirements;
typedef struct LiteRtTensorT*                   LiteRtTensor;
typedef struct LiteRtSignatureT*                LiteRtSignature;
typedef struct LiteRtSubgraphT*                 LiteRtSubgraph;

typedef int    LiteRtStatus;
typedef size_t LiteRtParamIndex;
typedef int    LiteRtHwAcceleratorSet;
enum { kLiteRtStatusOk = 0 };
#define kLiteRtHwAcceleratorNpu (1 << 2)
#define kLiteRtHwAcceleratorCpu (1 << 0)

typedef enum {
  kLiteRtAnyTypeNone = 0, kLiteRtAnyTypeBool = 1, kLiteRtAnyTypeInt = 2,
  kLiteRtAnyTypeReal = 3, kLiteRtAnyTypeString = 8, kLiteRtAnyTypeVoidPtr = 9,
} LiteRtAnyType;
typedef struct {
  LiteRtAnyType type;
  union { bool bool_value; int64_t int_value; double real_value;
          const char* str_value; const void* ptr_value; };
} LiteRtAny;

typedef enum {
  kLiteRtEnvOptionTagCompilerPluginLibraryDir = 0,
  kLiteRtEnvOptionTagDispatchLibraryDir       = 1,
  kLiteRtEnvOptionTagCompilerCacheDir         = 18,  // JIT cache: <cache>/<model>/<content_hash>/<config_hash>.tflite
  kLiteRtEnvOptionTagCompilerCacheMaxConfigsPerModel = 26,
  kLiteRtEnvOptionTagCompilerCacheMaxTotalSize       = 27,
} LiteRtEnvOptionTag;
typedef struct { LiteRtEnvOptionTag tag; LiteRtAny value; } LiteRtEnvOption;

typedef enum {
  kLiteRtTensorBufferLockModeRead = 0,
  kLiteRtTensorBufferLockModeWrite = 1,
  kLiteRtTensorBufferLockModeReadWrite = 2,
} LiteRtTensorBufferLockMode;

#define LITERT_TENSOR_MAX_RANK 8
typedef struct {
  unsigned int rank : 7;
  bool         has_strides : 1;
  int32_t      dimensions[LITERT_TENSOR_MAX_RANK];
  uint32_t     strides[LITERT_TENSOR_MAX_RANK];
} LiteRtLayout;
#define kLiteRtElementTypeFloat32 1
#define kLiteRtElementTypeInt32   2
typedef struct { int32_t element_type; LiteRtLayout layout; } LiteRtRankedTensorType;

static inline const char* LiteRtGetStatusString(LiteRtStatus status) {
  switch (status) {
    case 0: return "kLiteRtStatusOk";
    default: return "kLiteRtStatusError";
  }
}
LiteRtStatus LiteRtCreateEnvironment(int num_options, const LiteRtEnvOption* options, LiteRtEnvironment* environment);
void         LiteRtDestroyEnvironment(LiteRtEnvironment environment);
// NOTE: 2-arg form — com.box.gallery's libLiteRt.so predates main's 3-arg (env) version.
LiteRtStatus LiteRtCreateModelFromFile(LiteRtEnvironment environment, const char* filename, LiteRtModel* model);
void         LiteRtDestroyModel(LiteRtModel model);
LiteRtStatus LiteRtCreateOptions(LiteRtOptions* options);
void         LiteRtDestroyOptions(LiteRtOptions options);
LiteRtStatus LiteRtSetOptionsHardwareAccelerators(LiteRtOptions options, LiteRtHwAcceleratorSet hardware_accelerators);
LiteRtStatus LiteRtCreateCompiledModel(LiteRtEnvironment environment, LiteRtModel model, LiteRtOptions compilation_options, LiteRtCompiledModel* compiled_model);
void         LiteRtDestroyCompiledModel(LiteRtCompiledModel compiled_model);
LiteRtStatus LiteRtCompiledModelIsFullyAccelerated(LiteRtCompiledModel compiled_model, bool* fully_accelerated);
LiteRtStatus LiteRtGetNumModelSignatures(LiteRtModel model, LiteRtParamIndex* num_signatures);
LiteRtStatus LiteRtGetModelSignature(LiteRtModel model, LiteRtParamIndex signature_index, LiteRtSignature* signature);
LiteRtStatus LiteRtGetNumSignatureInputs(LiteRtSignature signature, LiteRtParamIndex* num_inputs);
LiteRtStatus LiteRtGetNumSignatureOutputs(LiteRtSignature signature, LiteRtParamIndex* num_outputs);
LiteRtStatus LiteRtGetSignatureInputTensorByIndex(LiteRtSignature signature, LiteRtParamIndex input_idx, LiteRtTensor* tensor);
LiteRtStatus LiteRtGetSignatureOutputTensorByIndex(LiteRtSignature signature, LiteRtParamIndex output_idx, LiteRtTensor* tensor);
LiteRtStatus LiteRtGetModelSubgraph(LiteRtModel model, LiteRtParamIndex subgraph_index, LiteRtSubgraph* subgraph);
LiteRtStatus LiteRtGetNumSubgraphInputs(LiteRtSubgraph subgraph, LiteRtParamIndex* num_inputs);
LiteRtStatus LiteRtGetNumSubgraphOutputs(LiteRtSubgraph subgraph, LiteRtParamIndex* num_outputs);
LiteRtStatus LiteRtGetSubgraphInput(LiteRtSubgraph subgraph, LiteRtParamIndex input_index, LiteRtTensor* input);
LiteRtStatus LiteRtGetSubgraphOutput(LiteRtSubgraph subgraph, LiteRtParamIndex output_index, LiteRtTensor* output);
LiteRtStatus LiteRtGetRankedTensorType(LiteRtTensor tensor, LiteRtRankedTensorType* ranked_tensor_type);
LiteRtStatus LiteRtGetCompiledModelInputBufferRequirements(LiteRtCompiledModel compiled_model, LiteRtParamIndex signature_index, LiteRtParamIndex input_index, LiteRtTensorBufferRequirements* buffer_requirements);
LiteRtStatus LiteRtGetCompiledModelOutputBufferRequirements(LiteRtCompiledModel compiled_model, LiteRtParamIndex signature_index, LiteRtParamIndex output_index, LiteRtTensorBufferRequirements* buffer_requirements);
LiteRtStatus LiteRtCreateManagedTensorBufferFromRequirements(LiteRtEnvironment env, const LiteRtRankedTensorType* tensor_type, LiteRtTensorBufferRequirements requirements, LiteRtTensorBuffer* buffer);
LiteRtStatus LiteRtLockTensorBuffer(LiteRtTensorBuffer tensor_buffer, void** host_mem_addr, LiteRtTensorBufferLockMode lock_mode);
LiteRtStatus LiteRtUnlockTensorBuffer(LiteRtTensorBuffer buffer);
LiteRtStatus LiteRtGetTensorBufferPackedSize(LiteRtTensorBuffer tensor_buffer, size_t* size);
LiteRtStatus LiteRtRunCompiledModel(LiteRtCompiledModel compiled_model, LiteRtParamIndex signature_index, size_t num_input_buffers, LiteRtTensorBuffer* input_buffers, size_t num_output_buffers, LiteRtTensorBuffer* output_buffers);
void         LiteRtDestroyTensorBuffer(LiteRtTensorBuffer buffer);
LiteRtStatus LiteRtGetSignatureInputName(LiteRtSignature signature, LiteRtParamIndex input_idx, const char** input_name);
LiteRtStatus LiteRtGetSignatureOutputName(LiteRtSignature signature, LiteRtParamIndex output_idx, const char** output_name);

#define CK(call) do {                                                       \
    LiteRtStatus _s = (call);                                               \
    if (_s != kLiteRtStatusOk) {                                            \
      fprintf(stderr, "[FAIL] %s\n        -> status %d  at %s:%d\n",         \
              #call, _s, __FILE__, __LINE__);                               \
      return 2;                                                             \
    }                                                                       \
  } while (0)

static double now_ms(void) {
  struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static size_t elem_count(const LiteRtRankedTensorType* t) {
  size_t n = 1;
  for (unsigned i = 0; i < t->layout.rank; ++i) n *= (size_t)t->layout.dimensions[i];
  return n;
}

static void describe(const char* tag, const LiteRtRankedTensorType* t) {
  fprintf(stderr, "  %s elem_type=%d dims=[", tag, t->element_type);
  for (unsigned i = 0; i < t->layout.rank; ++i)
    fprintf(stderr, "%s%d", i ? "," : "", t->layout.dimensions[i]);
  fprintf(stderr, "]\n");
}

// usage: motion_run <compiled.tflite> <dispatch_dir> <outprefix> <iters> name=in.bin [name=in.bin ...]
int main(int argc, char** argv) {
  if (argc < 6) { fprintf(stderr, "usage: %s <model> <dispatch_dir> <outprefix> <iters> <in0> [in1...]\n", argv[0]); return 1; }
  int iters = atoi(argv[4]), nin = argc - 5;
  if (nin > 16) { fprintf(stderr, "[FAIL] too many inputs\n"); return 1; }
  dup2(2, 1);
  double t0 = now_ms();
  LiteRtEnvOption eo[5]; int neo = 1;
  eo[0].tag = kLiteRtEnvOptionTagDispatchLibraryDir; eo[0].value.type = kLiteRtAnyTypeString; eo[0].value.str_value = argv[2];
  const char* plugin_dir = getenv("MR_PLUGIN_DIR");   // gnarl: set => JIT through the compiler plugins in that dir
  if (plugin_dir && *plugin_dir) {
    eo[1].tag = kLiteRtEnvOptionTagCompilerPluginLibraryDir; eo[1].value.type = kLiteRtAnyTypeString; eo[1].value.str_value = plugin_dir; neo = 2;
    fprintf(stderr, "compiler plugin dir: %s\n", plugin_dir);
  }
  const char* cache_dir = getenv("MR_CACHE_DIR");     // JIT cache dir (LiteRT CompilerCacheDir); 2nd launch = cache hit
  if (cache_dir && *cache_dir) {
    eo[neo].tag = kLiteRtEnvOptionTagCompilerCacheDir; eo[neo].value.type = kLiteRtAnyTypeString; eo[neo].value.str_value = cache_dir; ++neo;
    fprintf(stderr, "compiler cache dir: %s\n", cache_dir);
  }
  LiteRtEnvironment env = NULL; CK(LiteRtCreateEnvironment(neo, eo, &env));
  LiteRtModel model = NULL; CK(LiteRtCreateModelFromFile(env, argv[1], &model));
  LiteRtOptions opts = NULL; CK(LiteRtCreateOptions(&opts));
  const char* cpu = getenv("MR_CPU");                  // MR_CPU=1: CPU reference run (plain fp32 model)
  CK(LiteRtSetOptionsHardwareAccelerators(opts, cpu && *cpu == '1' ? kLiteRtHwAcceleratorCpu : kLiteRtHwAcceleratorNpu));
  LiteRtCompiledModel cm = NULL; CK(LiteRtCreateCompiledModel(env, model, opts, &cm));
  bool fully = false; CK(LiteRtCompiledModelIsFullyAccelerated(cm, &fully));
  double t_load = now_ms() - t0;
  LiteRtSignature sig = NULL; CK(LiteRtGetModelSignature(model, 0, &sig));
  LiteRtParamIndex n_in = 0, n_out = 0;
  CK(LiteRtGetNumSignatureInputs(sig, &n_in)); CK(LiteRtGetNumSignatureOutputs(sig, &n_out));
  if ((int)n_in != nin) { fprintf(stderr, "[FAIL] model has %zu inputs, got %d files\n", (size_t)n_in, nin); return 3; }
  if (n_out > 16) { fprintf(stderr, "[FAIL] too many outputs\n"); return 3; }
  LiteRtTensorBuffer ins[16], outs[16];
  for (int i = 0; i < nin; ++i) {
    const char* nm = NULL; CK(LiteRtGetSignatureInputName(sig, i, &nm));
    const char* fp = NULL; size_t nl = strlen(nm);
    for (int a = 5; a < argc; ++a) if (!strncmp(argv[a], nm, nl) && argv[a][nl] == '=') fp = argv[a] + nl + 1;
    if (!fp) { fprintf(stderr, "[FAIL] no file given for input '%s'\n", nm); return 3; }
    fprintf(stderr, "  [%d] %s <- %s\n", i, nm, fp);
    LiteRtTensor t = NULL; CK(LiteRtGetSignatureInputTensorByIndex(sig, i, &t));
    LiteRtRankedTensorType ty; memset(&ty, 0, sizeof ty); CK(LiteRtGetRankedTensorType(t, &ty));
    describe("input ", &ty);
    LiteRtTensorBufferRequirements rq = NULL; CK(LiteRtGetCompiledModelInputBufferRequirements(cm, 0, i, &rq));
    CK(LiteRtCreateManagedTensorBufferFromRequirements(env, &ty, rq, &ins[i]));
    size_t sz = 0; CK(LiteRtGetTensorBufferPackedSize(ins[i], &sz));
    FILE* f = fopen(fp, "rb");
    void* h = NULL; CK(LiteRtLockTensorBuffer(ins[i], &h, kLiteRtTensorBufferLockModeWrite));
    size_t got = f ? fread(h, 1, sz, f) : 0;
    CK(LiteRtUnlockTensorBuffer(ins[i]));
    if (f) fclose(f);
    if (got != sz) { fprintf(stderr, "[FAIL] %s: read %zu of %zu B\n", fp, got, sz); return 3; }
  }
  for (size_t o = 0; o < n_out; ++o) {
    LiteRtTensor ot = NULL; CK(LiteRtGetSignatureOutputTensorByIndex(sig, o, &ot));
    LiteRtRankedTensorType oty; memset(&oty, 0, sizeof oty); CK(LiteRtGetRankedTensorType(ot, &oty));
    describe("output", &oty);
    LiteRtTensorBufferRequirements orq = NULL; CK(LiteRtGetCompiledModelOutputBufferRequirements(cm, 0, o, &orq));
    CK(LiteRtCreateManagedTensorBufferFromRequirements(env, &oty, orq, &outs[o]));
  }
  double t1 = now_ms(); CK(LiteRtRunCompiledModel(cm, 0, nin, ins, n_out, outs)); double t_first = now_ms() - t1;
  double best = 1e30, sum = 0;
  for (int i = 0; i < iters; ++i) {
    double a = now_ms(); CK(LiteRtRunCompiledModel(cm, 0, nin, ins, n_out, outs)); double d = now_ms() - a;
    sum += d; if (d < best) best = d;
  }
  char path[4096];
  for (size_t o = 0; o < n_out; ++o) {
    size_t osz = 0; CK(LiteRtGetTensorBufferPackedSize(outs[o], &osz));
    void* oh = NULL; CK(LiteRtLockTensorBuffer(outs[o], &oh, kLiteRtTensorBufferLockModeRead));
    const char* on = NULL; CK(LiteRtGetSignatureOutputName(sig, o, &on));
    snprintf(path, sizeof path, "%s.%s.bin", argv[3], on);
    FILE* f = fopen(path, "wb"); if (f) { fwrite(oh, 1, osz, f); fclose(f); }
    CK(LiteRtUnlockTensorBuffer(outs[o]));
  }
  fprintf(stderr, "RESULT model=%s fully_accel=%d load_ms=%.1f first_ms=%.3f avg_ms=%.3f best_ms=%.3f iters=%d outputs=%zu\n",
          argv[1], fully, t_load, t_first, iters ? sum / iters : 0.0, best, iters, (size_t)n_out);
  for (size_t o = 0; o < n_out; ++o) LiteRtDestroyTensorBuffer(outs[o]);
  for (int i = 0; i < nin; ++i) LiteRtDestroyTensorBuffer(ins[i]);
  LiteRtDestroyCompiledModel(cm); LiteRtDestroyOptions(opts); LiteRtDestroyModel(model); LiteRtDestroyEnvironment(env);
  return 0;
}
