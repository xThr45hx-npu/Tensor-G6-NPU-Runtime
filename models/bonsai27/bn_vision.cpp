// bn_vision: Bonsai-27B vision front-end for bonsai_npu = llama.cpp's mtmd (Qwen3-VL clip graph) on the GPU (ggml-vulkan with the
// direct Android HAL patch -> PowerVR cooperative matrix). Built on the PC with the NDK as libbn_vision.so (static ggml/llama/mtmd
// inside, only bnv_* exported) and dlopened by the engine. The text model is loaded vocab-only (tokenizer + markers, no weights).
//   bnv_init(text_gguf, mmproj, use_gpu, n_threads) -> ctx
//   bnv_prompt(ctx, text_with_markers, image_paths, n) -> chunks: text = token ids; image = n x n_embd embeddings + per-token
//     (t, x, y) M-RoPE positions relative to the chunk start, and n_pos = positions the chunk consumes in the decoder.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "gguf.h"

extern "C" {
typedef struct { int kind; int n; const int32_t *tok; const float *embd; const uint32_t *pos; int n_pos; double ms; } bnv_chunk;   // kind 0 text, 1 image
__attribute__((visibility("default"))) void *bnv_init(const char *text_gguf, const char *mmproj, int use_gpu, int n_threads);
__attribute__((visibility("default"))) int bnv_prompt(void *ctx, const char *text, const char *const *images, int n_images, const bnv_chunk **chunks, int *n_chunks);
__attribute__((visibility("default"))) int bnv_n_embd(void *ctx);
__attribute__((visibility("default"))) const char *bnv_marker(void);
__attribute__((visibility("default"))) void bnv_free(void *ctx);
}

struct bnv {
  llama_model *model = nullptr; mtmd_context *mctx = nullptr; int n_embd = 0;
  std::vector<bnv_chunk> out; std::vector<std::vector<int32_t>> toks; std::vector<std::vector<float>> embd; std::vector<std::vector<uint32_t>> pos;
};

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void *bnv_init(const char *text_gguf, const char *mmproj, int use_gpu, int n_threads) {
  setenv("GGML_DISABLE_G6NPU", "1", 1);                         // the NPU backend must not be picked as the "GPU"
  llama_backend_init();
  auto *b = new bnv;
  llama_model_params mp = llama_model_default_params(); mp.vocab_only = true;
  b->model = llama_model_load_from_file(text_gguf, mp);
  if (!b->model) { fprintf(stderr, "[bn_vision] cannot load vocab from %s\n", text_gguf); delete b; return nullptr; }
  mtmd_context_params p = mtmd_context_params_default(); p.use_gpu = use_gpu != 0; p.n_threads = n_threads; p.print_timings = false;
  p.image_max_tokens = getenv("BNV_MAX_TOKENS") ? atoi(getenv("BNV_MAX_TOKENS")) : 576;   // larger images exceed GPU buffer limits at warmup
  if (getenv("BNV_FA")) p.flash_attn_type = (llama_flash_attn_type)atoi(getenv("BNV_FA"));   // -1 auto, 0 off, 1 on
  p.warmup = !(getenv("BNV_WARMUP") && !atoi(getenv("BNV_WARMUP")));

  double t = now_ms();
  b->mctx = mtmd_init_from_file(mmproj, b->model, p);
  if (!b->mctx) { fprintf(stderr, "[bn_vision] cannot load %s\n", mmproj); llama_model_free(b->model); delete b; return nullptr; }
  gguf_init_params gp = { /*no_alloc*/ true, /*ctx*/ nullptr }; gguf_context *g = gguf_init_from_file(mmproj, gp);   // vocab-only model has no n_embd
  if (g) { const int64_t k = gguf_find_key(g, "clip.vision.projection_dim"); if (k >= 0) b->n_embd = (int)gguf_get_val_u32(g, k); gguf_free(g); }
  if (b->n_embd <= 0) { fprintf(stderr, "[bn_vision] no clip.vision.projection_dim in %s\n", mmproj); bnv_free(b); return nullptr; }
  fprintf(stderr, "[bn_vision] %s loaded in %.0f ms (%s), n_embd %d, mrope %d\n", mmproj, now_ms() - t, use_gpu ? "GPU" : "CPU", b->n_embd, (int)mtmd_decode_use_mrope(b->mctx));
  return b;
}

int bnv_n_embd(void *ctx) { return ((bnv *)ctx)->n_embd; }
const char *bnv_marker(void) { return mtmd_default_marker(); }

int bnv_prompt(void *ctx, const char *text, const char *const *images, int n_images, const bnv_chunk **chunks, int *n_chunks) {
  auto *b = (bnv *)ctx; b->out.clear(); b->toks.clear(); b->embd.clear(); b->pos.clear();
  std::vector<mtmd::bitmap> bm; std::vector<const mtmd_bitmap *> bp;
  for (int i = 0; i < n_images; ++i) {
    mtmd_helper_bitmap_wrapper w = mtmd_helper_bitmap_init_from_file(b->mctx, images[i], false);
    if (!w.bitmap) { fprintf(stderr, "[bn_vision] cannot read image %s\n", images[i]); return -1; }
    bm.emplace_back(w.bitmap); bp.push_back(w.bitmap);
  }
  mtmd_input_text in = { text, strlen(text), /*add_special*/ false, /*parse_special*/ true };
  mtmd::input_chunks ch(mtmd_input_chunks_init());
  if (int r = mtmd_tokenize(b->mctx, ch.ptr.get(), &in, bp.data(), bp.size())) { fprintf(stderr, "[bn_vision] tokenize failed %d\n", r); return -1; }
  const size_t nc = mtmd_input_chunks_size(ch.ptr.get());
  b->toks.resize(nc); b->embd.resize(nc); b->pos.resize(nc);
  for (size_t i = 0; i < nc; ++i) {
    const mtmd_input_chunk *c = mtmd_input_chunks_get(ch.ptr.get(), i); bnv_chunk o = {};
    if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
      size_t n = 0; const llama_token *t = mtmd_input_chunk_get_tokens_text(c, &n);
      b->toks[i].assign(t, t + n); o.kind = 0; o.n = (int)n; o.tok = b->toks[i].data(); o.n_pos = (int)n;
    } else if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
      const mtmd_image_tokens *it = mtmd_input_chunk_get_tokens_image(c); const size_t n = mtmd_image_tokens_get_n_tokens(it);
      double t = now_ms();
      if (mtmd_encode_chunk(b->mctx, c)) { fprintf(stderr, "[bn_vision] encode failed\n"); return -1; }
      o.ms = now_ms() - t;
      const float *e = mtmd_get_output_embd(b->mctx); b->embd[i].assign(e, e + n * b->n_embd);
      b->pos[i].resize(n * 3);
      for (size_t k = 0; k < n; ++k) { mtmd_decoder_pos p = mtmd_image_tokens_get_decoder_pos(it, 0, k); b->pos[i][3 * k] = p.t; b->pos[i][3 * k + 1] = p.x; b->pos[i][3 * k + 2] = p.y; }
      o.kind = 1; o.n = (int)n; o.embd = b->embd[i].data(); o.pos = b->pos[i].data(); o.n_pos = (int)mtmd_input_chunk_get_n_pos(c);
    } else { fprintf(stderr, "[bn_vision] unsupported chunk type\n"); return -1; }
    b->out.push_back(o);
  }
  *chunks = b->out.data(); *n_chunks = (int)b->out.size(); return 0;
}

void bnv_free(void *ctx) { auto *b = (bnv *)ctx; if (!b) return; mtmd_free(b->mctx); llama_model_free(b->model); delete b; }
