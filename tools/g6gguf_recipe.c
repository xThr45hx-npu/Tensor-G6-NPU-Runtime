// g6gguf_recipe — build the all-NPU recipe GGUF for LFM2.5-8B-A1B: everything from an input GGUF (Gnarl's rotated
// per-channel Q4_0 expert export), with the non-expert matmul weights and token_embd replaced by their BF16 originals
// (raw bf16.<hf name>.bin files), so libnpu_g6 quantizes int8 per-channel from BF16 (the measured recipe) and the CPU
// embedding lookup stays BF16. Streams tensor data (low memory). Each replacement is checked against the dequantized
// input tensor (cosine on the first rows) to catch layout/permutation mismatches.
//   g6gguf_recipe <in.gguf> <bf16 dir> <out.gguf>
// Build: clang -O2 -I<llama.cpp>/ggml/include g6gguf_recipe.c <build>/ggml/src/libggml-base.a -lm -lpthread
#include "ggml.h"
#include "gguf.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int hf_name(const char *g, char *out, size_t n) {     // GGUF tensor → HF tensor name (only the replaced ones)
  int L; char rest[128];
  if (!strcmp(g, "token_embd.weight")) { snprintf(out, n, "model.embed_tokens.weight"); return 1; }
  if (sscanf(g, "blk.%d.%127s", &L, rest) != 2) return 0;
  static const char *map[][2] = { {"attn_q.weight", "self_attn.q_proj.weight"}, {"attn_k.weight", "self_attn.k_proj.weight"},
    {"attn_v.weight", "self_attn.v_proj.weight"}, {"attn_output.weight", "self_attn.out_proj.weight"},
    {"shortconv.in_proj.weight", "conv.in_proj.weight"}, {"shortconv.out_proj.weight", "conv.out_proj.weight"},
    {"ffn_gate.weight", "feed_forward.w1.weight"}, {"ffn_up.weight", "feed_forward.w3.weight"}, {"ffn_down.weight", "feed_forward.w2.weight"} };
  for (size_t i = 0; i < sizeof map / sizeof map[0]; ++i) if (!strcmp(rest, map[i][0])) { snprintf(out, n, "model.layers.%d.%s", L, map[i][1]); return 1; }
  return 0;
}
static float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static int copy_range(FILE *in, long off, size_t n, FILE *out) {
  static char buf[1 << 20]; if (fseek(in, off, SEEK_SET)) return -1;
  while (n) { size_t k = n < sizeof buf ? n : sizeof buf; if (fread(buf, 1, k, in) != k || fwrite(buf, 1, k, out) != k) return -1; n -= k; }
  return 0;
}
int main(int argc, char **argv) {
  if (argc < 4) { fprintf(stderr, "usage: %s <in.gguf> <bf16 dir> <out.gguf>\n", argv[0]); return 1; }
  struct ggml_context *meta = NULL; struct gguf_init_params ip = { /*no_alloc*/ true, &meta };
  struct gguf_context *gi = gguf_init_from_file(argv[1], ip); if (!gi) { fprintf(stderr, "cannot read %s\n", argv[1]); return 2; }
  struct gguf_context *go = gguf_init_empty(); gguf_set_kv(go, gi);
  const int64_t nt = gguf_get_n_tensors(gi); char hf[256], path[1024]; int nrep = 0;
  for (int64_t i = 0; i < nt; ++i) {
    const char *name = gguf_get_tensor_name(gi, i); struct ggml_tensor *t = ggml_get_tensor(meta, name); gguf_add_tensor(go, t);
    if (hf_name(name, hf, sizeof hf)) { gguf_set_tensor_type(go, name, GGML_TYPE_BF16); ++nrep; }
  }
  FILE *fi = fopen(argv[1], "rb"), *fo = fopen(argv[3], "wb"); if (!fi || !fo) { perror("open"); return 3; }
  size_t ms = gguf_get_meta_size(go); void *mb = malloc(ms); gguf_get_meta_data(go, mb); fwrite(mb, 1, ms, fo); free(mb);
  const size_t align = gguf_get_alignment(go), din = gguf_get_data_offset(gi); size_t written = 0; static const char zeros[256] = {0};
  for (int64_t i = 0; i < nt; ++i) {
    const char *name = gguf_get_tensor_name(go, i); const int64_t ii = gguf_find_tensor(gi, name);
    struct ggml_tensor *t = ggml_get_tensor(meta, name); size_t sz = gguf_get_tensor_size(go, i);
    if (gguf_get_tensor_offset(go, i) != written) { fprintf(stderr, "offset mismatch at %s\n", name); return 4; }
    if (hf_name(name, hf, sizeof hf)) {
      snprintf(path, sizeof path, "%s/bf16.%s.bin", argv[2], hf); FILE *fb = fopen(path, "rb"); if (!fb) { perror(path); return 5; }
      fseek(fb, 0, SEEK_END); long fl = ftell(fb); fseek(fb, 0, SEEK_SET);
      if ((size_t)fl != sz) { fprintf(stderr, "%s: bf16 file %ld B, tensor needs %zu B\n", name, fl, sz); return 6; }
      // sanity: cosine of the first rows vs the dequantized input tensor
      const int64_t K = t->ne[0], rows = t->ne[1] < 64 ? t->ne[1] : 64; uint16_t *b = malloc(K * rows * 2); float *ref = malloc(K * rows * 4);
      if (fread(b, 2, K * rows, fb) != (size_t)(K * rows)) return 7;
      const size_t rb = ggml_row_size(gguf_get_tensor_type(gi, ii), K); char *raw = malloc(rb * rows);
      fseek(fi, (long)(din + gguf_get_tensor_offset(gi, ii)), SEEK_SET); if (fread(raw, 1, rb * rows, fi) != rb * rows) return 7;
      const struct ggml_type_traits *tr = ggml_get_type_traits(gguf_get_tensor_type(gi, ii)); for (int64_t r = 0; r < rows; ++r) tr->to_float(raw + r * rb, ref + r * K, K);
      double ab = 0, aa = 0, bb = 0; for (int64_t k = 0; k < K * rows; ++k) { double x = bf2f(b[k]), y = ref[k]; ab += x * y; aa += x * x; bb += y * y; }
      double cs = ab / sqrt(aa * bb); free(b); free(ref); free(raw);
      printf("%-36s %-6s -> BF16  cos(first %ld rows) %.5f\n", name, ggml_type_name(gguf_get_tensor_type(gi, ii)), (long)rows, cs);
      if (!(cs > 0.98)) { fprintf(stderr, "%s: BF16 does not match the input tensor (cos %.4f) — layout mismatch\n", name, cs); return 8; }
      fseek(fb, 0, SEEK_SET); static char buf[1 << 20]; size_t n = sz;
      while (n) { size_t k = n < sizeof buf ? n : sizeof buf; if (fread(buf, 1, k, fb) != k || fwrite(buf, 1, k, fo) != k) return 9; n -= k; }
      fclose(fb);
    } else if (copy_range(fi, (long)(din + gguf_get_tensor_offset(gi, ii)), sz, fo)) { fprintf(stderr, "copy %s failed\n", name); return 10; }
    written += sz; size_t pad = GGML_PAD(written, align) - written; fwrite(zeros, 1, pad, fo); written += pad;
  }
  fclose(fo); fclose(fi); printf("wrote %s: %ld tensors, %d replaced with BF16, data %zu B\n", argv[3], (long)nt, nrep, written);
  gguf_free(go); gguf_free(gi); ggml_free(meta); return 0;
}
