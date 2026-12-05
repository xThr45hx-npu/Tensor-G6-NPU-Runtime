// bnv_test <libbn_vision.so> <text.gguf> <mmproj.gguf> <image> <out.f32> [use_gpu=1] [threads=4]
// Encodes one image inside a chat prompt via libbn_vision, prints the chunk layout and timing, writes the image embeddings
// (n x n_embd f32) to out.f32 and the per-token (t, x, y) positions to out.f32.pos (u32).
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef struct { int kind; int n; const int32_t *tok; const float *embd; const uint32_t *pos; int n_pos; double ms; } bnv_chunk;
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
int main(int argc, char **argv) {
  if (argc < 6) { fprintf(stderr, "usage: %s lib text.gguf mmproj image out.f32 [gpu] [threads]\n", argv[0]); return 1; }
  void *L = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL); if (!L) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
  void *(*init)(const char *, const char *, int, int) = dlsym(L, "bnv_init");
  int (*prompt)(void *, const char *, const char *const *, int, const bnv_chunk **, int *) = dlsym(L, "bnv_prompt");
  int (*n_embd)(void *) = dlsym(L, "bnv_n_embd"); const char *(*marker)(void) = dlsym(L, "bnv_marker"); void (*fr)(void *) = dlsym(L, "bnv_free");
  if (!init || !prompt || !n_embd || !marker || !fr) { fprintf(stderr, "missing bnv_* symbols\n"); return 1; }
  const int gpu = argc > 6 ? atoi(argv[6]) : 1, th = argc > 7 ? atoi(argv[7]) : 4;
  double t0 = now_ms(); void *c = init(argv[2], argv[3], gpu, th); if (!c) return 1; printf("init %.0f ms\n", now_ms() - t0);
  char text[512]; snprintf(text, sizeof text, "<|im_start|>user\n%sDescribe this image.<|im_end|>\n<|im_start|>assistant\n", marker());
  const char *imgs[1] = { argv[4] }; const bnv_chunk *ch; int nc;
  for (int rep = 0; rep < 2; ++rep) {                           // run twice: first includes pipeline creation / warm-up
    t0 = now_ms(); if (prompt(c, text, imgs, 1, &ch, &nc)) return 1; const double tot = now_ms() - t0;
    printf("pass %d: %d chunks, %.0f ms total\n", rep, nc, tot);
    for (int i = 0; i < nc; ++i) {
      if (ch[i].kind == 0) { printf("  text  %3d tokens:", ch[i].n); for (int k = 0; k < ch[i].n && k < 12; ++k) printf(" %d", ch[i].tok[k]); printf("%s\n", ch[i].n > 12 ? " ..." : ""); }
      else {
        uint32_t mx = 0, my = 0; for (int k = 0; k < ch[i].n; ++k) { if (ch[i].pos[3 * k + 1] > mx) mx = ch[i].pos[3 * k + 1]; if (ch[i].pos[3 * k + 2] > my) my = ch[i].pos[3 * k + 2]; }
        double s = 0, s2 = 0; const size_t ne = (size_t)ch[i].n * n_embd(c); for (size_t k = 0; k < ne; ++k) { s += ch[i].embd[k]; s2 += (double)ch[i].embd[k] * ch[i].embd[k]; }
        printf("  image %3d tokens (grid %u x %u, n_pos %d), encode %.0f ms, embd mean %.4g rms %.4g\n", ch[i].n, mx + 1, my + 1, ch[i].n_pos, ch[i].ms, s / ne, __builtin_sqrt(s2 / ne));
        if (rep == 1) { FILE *f = fopen(argv[5], "wb"); fwrite(ch[i].embd, 4, ne, f); fclose(f); char p[600]; snprintf(p, sizeof p, "%s.pos", argv[5]);
          f = fopen(p, "wb"); fwrite(ch[i].pos, 4, (size_t)ch[i].n * 3, f); fclose(f); }
      }
    }
  }
  fr(c); return 0;
}
