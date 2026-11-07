// g6serve_plugin.c — TEST ONLY. A LiteRT compiler plugin that does no compiling: Partition claims every op into
// partition 0, Compile returns precompiled Google Tensor bytecode (the DISPATCH payload a beta-SDK AOT build carries)
// read from a file. Gate for docs/LITERT_JIT.md option A: does stock LiteRT JIT + stock Google Tensor dispatch run it?
// ABI: the pre-2026-10-20 "direct symbol" plugin ABI (17 exports), as spoken by com.box.gallery's libLiteRt.so and its
// libLiteRtCompilerPlugin_google_tensor.so (version 0.1.0, supported hardware NPU, manufacturer "Google").
// LiteRT model C API calls (op lists) are resolved from the host's libLiteRt.so with dlsym(RTLD_DEFAULT).
// Env: G6SERVE_BYTECODE=<file> (required), G6SERVE_ENTRY=<entry point, default subgraph_0_fn>, G6SERVE_SOC=<Tensor_G6>.
// Build (NDK): aarch64-linux-android31-clang -O2 -shared -fPIC -fvisibility=hidden -o libLiteRtCompilerPlugin_g6serve.so g6serve_plugin.c -ldl
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int LiteRtStatus;
enum { kOk = 0, kInvalidArgument = 1, kRuntimeFailure = 3, kUnsupported = 5, kNotFound = 6 };
typedef size_t LiteRtParamIndex;
typedef struct { int major, minor, patch; } LiteRtApiVersion;
typedef void *LiteRtSubgraph, *LiteRtOp, *LiteRtOpList, *LiteRtModel, *LiteRtEnvironmentOptions, *LiteRtOptions;
typedef struct LiteRtCompilerContext LiteRtCompilerContext;
typedef struct { void *pattern; } LiteRtTransformation;
typedef struct { char soc[32]; } *LiteRtCompilerPlugin;
typedef struct { void *bc; size_t n; char entry[128]; } *LiteRtCompiledResult;

#define API __attribute__((visibility("default")))
#define LOG(...) fprintf(stderr, "[g6serve] " __VA_ARGS__)

static void *host(const char *name) {
  void *f = dlsym(RTLD_DEFAULT, name);
  if (!f) LOG("missing host symbol %s\n", name);
  return f;
}

API LiteRtStatus LiteRtGetCompilerPluginVersion(LiteRtApiVersion *v) {
  if (!v) return kInvalidArgument;
  v->major = 0; v->minor = 1; v->patch = 0;
  return kOk;
}

API const char *LiteRtGetCompilerPluginSocManufacturer(void) { return "Google"; }

API LiteRtStatus LiteRtCreateCompilerPlugin(const LiteRtCompilerContext *ctx, LiteRtCompilerPlugin *plugin,
                                            LiteRtEnvironmentOptions env, LiteRtOptions options) {
  (void)ctx; (void)env; (void)options;
  if (!plugin) return kInvalidArgument;
  *plugin = calloc(1, sizeof(**plugin));
  const char *soc = getenv("G6SERVE_SOC");
  snprintf((*plugin)->soc, sizeof((*plugin)->soc), "%s", soc && *soc ? soc : "Tensor_G6");
  LOG("created (soc %s)\n", (*plugin)->soc);
  return kOk;
}

API void LiteRtDestroyCompilerPlugin(LiteRtCompilerPlugin plugin) { free(plugin); }

API LiteRtStatus LiteRtGetCompilerPluginSupportedHardware(LiteRtCompilerPlugin plugin, int *hw) {
  if (!plugin || !hw) return kInvalidArgument;
  *hw = 1 << 2;  // kLiteRtHwAcceleratorNpu
  return kOk;
}

API LiteRtStatus LiteRtGetNumCompilerPluginSupportedSocModels(LiteRtCompilerPlugin plugin, LiteRtParamIndex *n) {
  if (!plugin || !n) return kInvalidArgument;
  *n = 1;
  return kOk;
}

API LiteRtStatus LiteRtGetCompilerPluginSupportedSocModel(LiteRtCompilerPlugin plugin, LiteRtParamIndex idx,
                                                          const char **name) {
  if (!plugin || !name || idx != 0) return kInvalidArgument;
  *name = plugin->soc;
  return kOk;
}

API LiteRtStatus LiteRtGetCompilerPluginSDKVersion(LiteRtCompilerPlugin plugin, const char **v) {
  if (!plugin || !v) return kInvalidArgument;
  *v = "g6serve-0.1";
  return kOk;
}

API LiteRtStatus LiteRtCompilerPluginPartition(LiteRtCompilerPlugin plugin, const char *soc_model,
                                               LiteRtSubgraph subgraph, LiteRtOpList selected_ops) {
  LiteRtStatus (*num_ops)(LiteRtSubgraph, LiteRtParamIndex *) = host("LiteRtGetNumSubgraphOps");
  LiteRtStatus (*get_op)(LiteRtSubgraph, LiteRtParamIndex, LiteRtOp *) = host("LiteRtGetSubgraphOp");
  LiteRtStatus (*push_op)(LiteRtOpList, LiteRtOp, LiteRtParamIndex) = host("LiteRtPushOp");
  if (!plugin || !num_ops || !get_op || !push_op) return kRuntimeFailure;
  LiteRtParamIndex n = 0;
  if (num_ops(subgraph, &n) != kOk) return kRuntimeFailure;
  for (LiteRtParamIndex i = 0; i < n; ++i) {
    LiteRtOp op = NULL;
    if (get_op(subgraph, i, &op) != kOk || push_op(selected_ops, op, 0) != kOk) return kRuntimeFailure;
  }
  LOG("partition: soc %s, claimed %zu/%zu ops into partition 0\n", soc_model ? soc_model : "?", n, n);
  return kOk;
}

API LiteRtStatus LiteRtCompilerPluginCompile(LiteRtCompilerPlugin plugin, const char *soc_model,
                                             LiteRtModel partitions, LiteRtCompiledResult *result) {
  if (!plugin || !result) return kInvalidArgument;
  LiteRtStatus (*num_sg)(LiteRtModel, LiteRtParamIndex *) = host("LiteRtGetNumModelSubgraphs");
  LiteRtParamIndex parts = 1;
  if (num_sg && num_sg(partitions, &parts) == kOk && parts != 1) {
    LOG("compile: %zu partitions, this test serves exactly one\n", parts);
    return kUnsupported;
  }
  const char *path = getenv("G6SERVE_BYTECODE"), *entry = getenv("G6SERVE_ENTRY");
  if (!path) { LOG("G6SERVE_BYTECODE not set\n"); return kNotFound; }
  FILE *f = fopen(path, "rb");
  if (!f) { LOG("cannot open %s\n", path); return kNotFound; }
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  LiteRtCompiledResult r = calloc(1, sizeof(*r));
  r->bc = malloc(n); r->n = (size_t)n;
  if (fread(r->bc, 1, r->n, f) != r->n) { fclose(f); free(r->bc); free(r); return kRuntimeFailure; }
  fclose(f);
  snprintf(r->entry, sizeof(r->entry), "%s", entry && *entry ? entry : "subgraph_0_fn");
  *result = r;
  LOG("compile: soc %s, served %zu B of precompiled bytecode from %s, entry %s (no compile)\n",
      soc_model ? soc_model : "?", r->n, path, r->entry);
  return kOk;
}

API void LiteRtDestroyCompiledResult(LiteRtCompiledResult r) {
  if (r) { free(r->bc); free(r); }
}

API LiteRtStatus LiteRtGetCompiledResultByteCode(LiteRtCompiledResult r, LiteRtParamIndex idx, const void **bc,
                                                 size_t *n) {
  if (!r || !bc || !n || idx != 0) return kInvalidArgument;
  *bc = r->bc; *n = r->n;
  return kOk;
}

API LiteRtStatus LiteRtCompiledResultNumByteCodeModules(LiteRtCompiledResult r, LiteRtParamIndex *n) {
  if (!r || !n) return kInvalidArgument;
  *n = 1;
  return kOk;
}

API LiteRtStatus LiteRtGetCompiledResultCallInfo(LiteRtCompiledResult r, LiteRtParamIndex call, const void **info,
                                                 size_t *size, LiteRtParamIndex *bc_idx) {
  if (!r || !info || !size || !bc_idx || call != 0) return kInvalidArgument;
  *info = r->entry; *size = strlen(r->entry); *bc_idx = 0;
  return kOk;
}

API LiteRtStatus LiteRtGetNumCompiledResultCalls(LiteRtCompiledResult r, LiteRtParamIndex *n) {
  if (!r || !n) return kInvalidArgument;
  *n = 1;
  return kOk;
}

API LiteRtStatus LiteRtCompilerPluginRegisterAllTransformations(LiteRtCompilerPlugin plugin,
                                                                LiteRtTransformation **t, LiteRtParamIndex *n) {
  if (!plugin || !t || !n) return kInvalidArgument;
  *t = NULL; *n = 0;
  return kOk;
}

API LiteRtStatus LiteRtCompilerPluginCheckCompilerCompatibility(LiteRtApiVersion v, LiteRtCompilerPlugin plugin,
                                                                LiteRtEnvironmentOptions env, LiteRtOptions options,
                                                                const char *soc_model) {
  (void)v; (void)plugin; (void)env; (void)options; (void)soc_model;
  return kOk;
}
