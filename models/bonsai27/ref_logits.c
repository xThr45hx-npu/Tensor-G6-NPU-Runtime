// ref_logits — llama.cpp CPU reference for bonsai_npu: decode tokens one by one, dump logits per position, then greedy-generate.
//   ref_logits <gguf> <out.f32> <n_gen> -p "prompt" | --tokens "id id ..."   [-t threads]
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "llama.h"
#include "ggml-backend.h"
// env REF_LAYER=N REF_LDUMP=file: dump the residual stream after layer N (tensor l_out-N) per decoded token
// env REF_NAMES="a-0,b-0,..." REF_DIR=dir: dump each named intermediate to dir/<name>.f32 (appended per token)
static void quiet(enum ggml_log_level l, const char *t, void *u) { (void)u; if (l >= GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }
static char g_want[64]; static FILE *g_ld; static char g_names[2048], *g_dir;
static bool want(const char *n) {
  if (g_want[0] && !strcmp(n, g_want)) return true;
  if (!g_names[0]) return false;
  size_t l = strlen(n); for (const char *p = g_names; (p = strstr(p, n)); p += l) if ((p == g_names || p[-1] == ',') && (p[l] == ',' || !p[l])) return true;
  return false;
}
static bool cb_eval(struct ggml_tensor *t, bool ask, void *u) {
  (void)u; if (ask) return want(t->name);
  if (!want(t->name)) return true;
  size_t n = ggml_nbytes(t); void *b = malloc(n); ggml_backend_tensor_get(t, b, 0, n);
  if (g_want[0] && !strcmp(t->name, g_want) && g_ld) fwrite(b, 1, n, g_ld);
  if (g_names[0] && g_dir) { char p[1024]; snprintf(p, sizeof p, "%s/%s.f32", g_dir, t->name); FILE *f = fopen(p, "ab"); if (f) { fwrite(b, 1, n, f); fclose(f); } }
  free(b); return true;
}
int main(int argc, char **argv) {
  if (argc < 6) { fprintf(stderr, "usage: %s <gguf> <out.f32> <n_gen> -p prompt|--tokens ids [-t n]\n", argv[0]); return 1; }
  int ngen = atoi(argv[3]), th = 4; const char *prompt = NULL, *toks = NULL;
  for (int a = 4; a < argc; ++a) { if (!strcmp(argv[a], "-p")) prompt = argv[++a]; else if (!strcmp(argv[a], "--tokens")) toks = argv[++a]; else if (!strcmp(argv[a], "-t")) th = atoi(argv[++a]); }
  llama_log_set(quiet, NULL); llama_backend_init();
  struct llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0;
  struct llama_model *m = llama_model_load_from_file(argv[1], mp); if (!m) return 1;
  const struct llama_vocab *v = llama_model_get_vocab(m); int nv = llama_vocab_n_tokens(v);
  struct llama_context_params cp = llama_context_default_params(); cp.n_ctx = 1024; cp.n_batch = 512; cp.n_threads = th; cp.n_threads_batch = th;
  if (getenv("REF_LAYER") && getenv("REF_LDUMP")) { snprintf(g_want, sizeof g_want, "l_out-%s", getenv("REF_LAYER")); g_ld = fopen(getenv("REF_LDUMP"), "wb"); }
  if (getenv("REF_NAMES") && getenv("REF_DIR")) { snprintf(g_names, sizeof g_names, "%s", getenv("REF_NAMES")); g_dir = getenv("REF_DIR"); }
  if (g_want[0] || g_names[0]) { cp.cb_eval = cb_eval; cp.cb_eval_user_data = NULL; }
  struct llama_context *c = llama_init_from_model(m, cp); if (!c) return 1;
  llama_token tk[1024]; int nt = 0;
  if (toks) { for (char *s = (char *)toks, *e; *s; s = e) { long x = strtol(s, &e, 10); if (e == s) break; tk[nt++] = (llama_token)x; } }
  else nt = llama_tokenize(v, prompt, strlen(prompt), tk, 1024, false, true);
  FILE *f = fopen(argv[2], "wb"); char piece[256];
  fprintf(stderr, "tokens:"); for (int i = 0; i < nt; ++i) fprintf(stderr, " %d", tk[i]); fprintf(stderr, "\n");
  for (int i = 0; i < nt + ngen; ++i) {
    struct llama_batch b = llama_batch_get_one(&tk[i], 1);
    if (llama_decode(c, b)) { fprintf(stderr, "decode failed\n"); return 1; }
    float *lg = llama_get_logits_ith(c, -1); fwrite(lg, 4, nv, f);
    if (i + 1 >= nt) { int best = 0; for (int k = 1; k < nv; ++k) if (lg[k] > lg[best]) best = k; if (i + 1 < nt + ngen) tk[i + 1] = best;
      int n = llama_token_to_piece(v, best, piece, sizeof piece, 0, false); fwrite(piece, 1, n > 0 ? n : 0, stdout); fflush(stdout); }
  }
  printf("\ngenerated ids:"); for (int i = nt; i < nt + ngen; ++i) printf(" %d", tk[i]); printf("\n");
  fclose(f); if (g_ld) fclose(g_ld); llama_free(c); llama_model_free(m); return 0;
}
